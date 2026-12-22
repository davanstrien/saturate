"""dataset_rows: id stability, strategies, limit/columns, streaming parity.

All in-memory (Dataset.from_dict / to_iterable_dataset) — no network.
"""

import json
from typing import Any

import pytest
from datasets import Dataset
from hypothesis import given
from hypothesis import strategies as st

from saturate import bucket_rows, content_id, dataset_rows, shard_of, stream


def ds():
    return Dataset.from_dict(
        {
            "text": ["alpha", "beta", "gamma", "alpha"],
            "key": ["a1", "b2", "c3", "a4"],
            "extra": [1, 2, 3, 4],
        }
    )


def test_index_ids_stable_across_iterations():
    one = list(dataset_rows(ds(), split="train"))
    two = list(dataset_rows(ds(), split="train"))
    assert one == two
    assert [i for i, _ in one] == [f"train:{n:09d}" for n in range(4)]
    assert one[0][1] == {"text": "alpha", "key": "a1", "extra": 1}


def test_streaming_object_matches_materialized():
    materialized = list(dataset_rows(ds()))
    streamed = list(dataset_rows(ds().to_iterable_dataset()))
    assert streamed == materialized


def test_limit_and_columns():
    rows = list(dataset_rows(ds(), columns=["text"], limit=2))
    assert rows == [("train:000000000", {"text": "alpha"}), ("train:000000001", {"text": "beta"})]


def test_content_ids_dedup_identical_rows():
    rows = list(dataset_rows(ds(), columns=["text"], ids="content"))
    assert rows[0][0] == content_id({"text": "alpha"})
    # rows 0 and 3 are identical content -> same id -> pump admits once
    assert rows[0][0] == rows[3][0]
    assert len({i for i, _ in rows}) == 3


def test_content_id_hashes_raw_bytes_by_content():
    """The same bytes give the same id in any buffer type and key order; different bytes give a
    different id; a JSON-only row keeps the id main gives, so resume holds."""
    audio = b"RIFF\x00\x01fake-wav"
    first = content_id({"audio": audio, "lang": "en"})
    assert content_id({"lang": "en", "audio": bytes(audio)}) == first
    assert content_id({"audio": bytearray(audio), "lang": "en"}) == first
    assert content_id({"audio": memoryview(audio), "lang": "en"}) == first
    assert content_id({"audio": audio + b"!", "lang": "en"}) != first
    assert content_id({"text": "row 7"}) == "0e88386f40ff2287"
    # ids from main for a nested row with a tuple, an int key and non-ASCII text
    nested = {"text": "café", "counts": {1: "v"}, "parts": ("a", ["b", {"z": 2.5, "n": None}])}
    assert content_id(nested) == "88ce69600839bfa0"


def test_content_id_hashes_nested_and_strided_bytes():
    nested = {"file": {"bytes": b"abc", "path": "a.wav"}, "parts": [b"x", b"y"]}
    assert content_id(nested) == content_id(
        {"parts": [b"x", b"y"], "file": {"path": "a.wav", "bytes": b"abc"}}
    )
    assert content_id({"b": memoryview(b"aXbXcX")[::2]}) == content_id({"b": b"abc"})


def test_a_row_with_bytes_never_shares_an_id_with_a_json_row():
    """A string that spells out a bytes hash is not the bytes: the hashed text names where the
    bytes are, so the two rows never share an id."""
    import hashlib

    spelled_out = {"x": hashlib.sha1(b"abc").hexdigest()}
    assert content_id({"x": b"abc"}) != content_id(spelled_out)
    # both rows hold bytes; only where the bytes are tells them apart
    abc, def_ = hashlib.sha1(b"abc").hexdigest(), hashlib.sha1(b"def").hexdigest()
    assert content_id({"x": b"abc", "y": def_}) != content_id({"x": abc, "y": b"def"})


def test_content_id_refuses_views_whose_items_are_not_single_bytes():
    from array import array

    with pytest.raises(TypeError, match="non-JSON"):
        content_id({"a": memoryview(array("i", [1, 2]))})
    with pytest.raises(TypeError, match="non-JSON"):
        content_id({"a": memoryview(b"abcdef").cast("B", (2, 3))})


def test_content_ids_from_an_undecoded_column_hash_the_bytes():
    files = Dataset.from_dict({"file": [{"bytes": b"x", "path": "a.wav"}, {"bytes": b"x", "path": "a.wav"}]})
    ids = [i for i, _ in dataset_rows(files, ids="content")]
    assert ids[0] == ids[1]
    assert ids[0] == content_id({"file": {"bytes": b"x", "path": "a.wav"}})


def test_column_ids():
    assert [i for i, _ in dataset_rows(ds(), ids="key")] == ["a1", "b2", "c3", "a4"]


def test_callable_ids_trusted_as_is():
    rows = list(dataset_rows(ds(), ids=lambda ex: f"pg-{ex['key']}"))
    assert [i for i, _ in rows] == ["pg-a1", "pg-b2", "pg-c3", "pg-a4"]


def test_unknown_id_column_raises():
    with pytest.raises(KeyError):
        list(dataset_rows(ds(), ids="nope"))


def test_revision_or_token_with_loaded_object_raises():
    # a silent no-op would void the index-id stability caveat
    with pytest.raises(ValueError, match="repo id string"):
        list(dataset_rows(ds(), revision="some-branch"))
    with pytest.raises(ValueError, match="repo id string"):
        list(dataset_rows(ds(), token="hf_x"))


def test_empty_columns_means_empty_rows_not_all():
    # columns=[] is not treated as columns=None
    rows = list(dataset_rows(ds(), columns=[], limit=1))
    assert rows == [("train:000000000", {})]


def test_id_strategy_producing_none_raises_loudly():
    # a broken callable does not collide every row on "None"
    with pytest.raises(ValueError, match="produced no id"):
        list(dataset_rows(ds(), ids=lambda ex: None))


def test_id_column_need_not_be_in_columns():
    # id lookup happens on the full example, before the column filter
    rows = list(dataset_rows(ds(), columns=["text"], ids="key", limit=2))
    assert rows == [("a1", {"text": "alpha"}), ("b2", {"text": "beta"})]


def test_a_none_or_empty_id_raises_instead_of_collapsing_rows():
    """A None or empty id raises. As the id "None", the first such row would run and the rest
    would be silently deduped."""
    import pytest

    from saturate.source import normalize

    with pytest.raises(ValueError, match="non-empty id"):
        list(normalize([{"k": None, "x": 1}], id_key="k"))
    with pytest.raises(ValueError, match="non-empty id"):
        list(normalize([{"x": 1}], id_fn=lambda row: ""))
    with pytest.raises(ValueError, match="non-empty id"):
        list(normalize([(None, {"x": 1})]))
    with pytest.raises(ValueError, match="non-empty id"):
        list(normalize([("", {"x": 1})]))
    assert [i for i, _ in normalize([{"k": 0}, {"k": "a"}], id_key="k")] == ["0", "a"]  # 0 is an id
    assert [i for i, _ in normalize([(0, {"x": 1}), ("a", {"x": 2})])] == ["0", "a"]


def test_id_key_with_id_carrying_tuples_raises_instead_of_being_ignored():
    import pytest

    from saturate.source import normalize

    with pytest.raises(TypeError, match="already carry an id"):
        list(normalize([("a", {"page_id": "p1"})], id_key="page_id"))


def test_rolling_map_keeps_none_items_and_what_follows():
    from concurrent.futures import ThreadPoolExecutor

    from saturate.source import rolling_map

    with ThreadPoolExecutor(2) as pool:
        # a None after the first window is an item, not "exhausted": nothing after it is lost
        assert list(rolling_map([1, 2, 3, None, 5], lambda x: x, pool, window=2)) == [1, 2, 3, None, 5]


def test_index_ids_name_the_dataset_config_and_revision(monkeypatch):
    """Index ids name the dataset, config and revision, so a second config (or another dataset)
    written to the same output is not skipped as done (#34)."""
    import datasets

    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **kw: ds())
    en = [i for i, _ in dataset_rows("org/books", "en", limit=2)]
    fr = [i for i, _ in dataset_rows("org/books", "fr", limit=2)]
    other = [i for i, _ in dataset_rows("org/papers", "en", limit=2)]
    pinned = [i for i, _ in dataset_rows("org/books", "en", revision="abc123", limit=2)]
    assert en == ["org/books:en:train:000000000", "org/books:en:train:000000001"]
    assert pinned[0] == "org/books@abc123:en:train:000000000"
    assert len(set(en) | set(fr) | set(other) | set(pinned)) == 8


def decode_counter(monkeypatch):
    """Record the "key" of every example datasets decodes."""
    import datasets

    calls = []
    real = datasets.Features.decode_example

    def counting(self, example, *a, **kw):
        calls.append(example.get("key"))
        return real(self, example, *a, **kw)

    monkeypatch.setattr(datasets.Features, "decode_example", counting)
    return calls


def test_shard_keeps_only_its_rows_and_decodes_nothing_else(monkeypatch):
    """Decoding before shard selection would waste the work on (K-1)/K of the rows (#34). With
    shard= and a repo id, a row of another shard is never decoded, streaming or not. An
    already-loaded object is iterated as it is: every row is decoded, and the shards are still
    disjoint and complete."""
    import datasets

    from saturate import shard_of

    calls = decode_counter(monkeypatch)
    big = Dataset.from_dict({"key": [f"k{i}" for i in range(40)]})
    whole = [i for i, _ in dataset_rows(big)]
    calls.clear()
    slices = [list(dataset_rows(big, shard=(r, 4))) for r in range(4)]
    assert sorted(i for s in slices for i, _ in s) == sorted(whole)  # disjoint and complete
    for rank, s in enumerate(slices):
        assert all(shard_of(i, 4) == rank for i, _ in s)
    assert len(calls) == 4 * 40  # an object you loaded: every shard decodes every row

    for loaded in (big.to_iterable_dataset(), big):  # streaming=True, streaming=False
        monkeypatch.setattr(datasets, "load_dataset", lambda *a, loaded=loaded, **kw: loaded)
        expected = [(i, row) for i, row in dataset_rows("org/keys") if shard_of(i, 4) == 2]
        calls.clear()
        streamed = list(dataset_rows("org/keys", shard=(2, 4)))
        assert streamed == expected
        assert len(calls) == len(streamed)  # only this shard's rows were decoded


def test_fractional_or_bool_shards_raise():
    """Fractional or bool shards raise: truncating (0.9, 2) to (0, 2) or (1.5, 1.8) to (1, 1)
    would quietly run a wrong shard."""
    from saturate import shard_select

    bad_shards: list[tuple[Any, Any]] = [(0.9, 2), (1.5, 1.8), (True, 2), (0, "4")]  # wrong on purpose
    for bad in bad_shards:
        with pytest.raises((ValueError, TypeError), match="shard"):
            shard_select(iter(()), *bad)


def test_transformed_iterable_is_never_decoded_twice(monkeypatch):
    """A filter or map on an IterableDataset decodes the example itself; decoding it again
    breaks images ('PngImageFile' object is not subscriptable). Such pipelines are iterated
    as they are, and every example is decoded exactly once."""
    from saturate import shard_of

    calls = decode_counter(monkeypatch)
    big = Dataset.from_dict({"key": [f"k{i}" for i in range(40)]})
    for transformed in (
        big.to_iterable_dataset().filter(lambda ex: True),
        big.to_iterable_dataset().map(lambda ex: ex),
    ):
        calls.clear()
        plain = [i for i, _ in dataset_rows(big)]
        calls.clear()
        got = list(dataset_rows(transformed, shard=(0, 4)))
        assert [i for i, _ in got] == [i for i in plain if shard_of(i, 4) == 0]
        assert len(calls) == len(set(calls))  # no example decoded twice


def test_sharded_image_dataset_through_a_filter():
    pytest.importorskip("PIL")
    import io

    from datasets import Features, Image, Value
    from PIL import Image as PILImage

    png = io.BytesIO()
    PILImage.new("RGB", (2, 2)).save(png, format="PNG")
    images = Dataset.from_dict(
        {"img": [{"bytes": png.getvalue(), "path": None}] * 8, "key": [f"k{i}" for i in range(8)]},
        features=Features({"img": Image(), "key": Value("string")}),
    )
    rows = list(dataset_rows(images.to_iterable_dataset().filter(lambda ex: True), shard=(0, 1)))
    assert len(rows) == 8 and all(hasattr(row["img"], "size") for _, row in rows)


def test_column_tuple_ids_read_columns_named_index_and_content():
    """("column", name) reads the real column even when it is literally called index or
    content, which the bare strings select as strategies; pushdown keeps that column."""
    named = Dataset.from_dict(
        {
            "index": ["i0", "i1", "i2"],
            "content": ["c0", "c1", "c2"],
            "text": ["a", "b", "c"],
        }
    )
    assert [i for i, _ in dataset_rows(named, ids="index")] == [f"train:{n:09d}" for n in range(3)]
    assert [i for i, _ in dataset_rows(named, ids="content")] == [
        content_id({"index": f"i{n}", "content": f"c{n}", "text": t}) for n, t in enumerate("abc")
    ]
    assert [i for i, _ in dataset_rows(named, ids=("column", "index"))] == ["i0", "i1", "i2"]
    assert [i for i, _ in dataset_rows(named, ids=("column", "content"))] == ["c0", "c1", "c2"]
    rows = list(dataset_rows(named, columns=["text"], ids=("column", "index"), limit=2))
    assert rows == [("i0", {"text": "a"}), ("i1", {"text": "b"})]
    rows = list(dataset_rows(named, columns=["text"], ids=("column", "content"), limit=2))
    assert rows == [("c0", {"text": "a"}), ("c1", {"text": "b"})]


def test_column_tuple_ids_work_with_late_shard_decode(monkeypatch):
    """A ("column", name) id is known before decoding, so repo-loaded datasets still decode
    only the selected shard's rows — including ("column", "content"), which is a column id,
    not the content-hash strategy."""
    from saturate import shard_of

    calls = decode_counter(monkeypatch)
    big = Dataset.from_dict(
        {
            "index": [f"i{i}" for i in range(40)],
            "content": [f"c{i}" for i in range(40)],
            "text": [f"t{i}" for i in range(40)],
        }
    )
    for loaded in (big.to_iterable_dataset(), big):
        _loaded(monkeypatch, loaded)
        for ids in (("column", "index"), ("column", "content")):
            whole = list(dataset_rows("org/keys", ids=ids))
            calls.clear()
            got = list(dataset_rows("org/keys", ids=ids, shard=(0, 2)))
            assert got == [(rid, row) for rid, row in whole if shard_of(rid, 2) == 0]
            assert got
            assert len(calls) == len(got)  # only this shard's rows were decoded
            calls.clear()
            selected = list(dataset_rows("org/keys", ids=ids, columns=["text"], shard=(0, 2)))
            assert selected == [(rid, {"text": row["text"]}) for rid, row in whole if shard_of(rid, 2) == 0]
            assert len(calls) == len(selected)


def test_invalid_ids_tuples_raise_before_loading(monkeypatch):
    import datasets

    def boom(*a, **k):
        raise AssertionError("load_dataset must not be called")

    monkeypatch.setattr(datasets, "load_dataset", boom)
    bad_ids: list[Any] = [("col", "x"), ("column",), ("column", ""), ("column", 123)]
    for bad in bad_ids:
        with pytest.raises(ValueError, match="ids tuple must be"):
            dataset_rows("org/ds", ids=bad)


def _image_dataset(n: int = 2) -> Dataset:
    from datasets import Features, Image, Value

    features = Features({"text": Value("string"), "img": Image()})
    return Dataset.from_dict(
        {"text": [f"t{i}" for i in range(n)], "img": [{"bytes": b"not an image", "path": None}] * n},
        features=features,
    )


@pytest.mark.parametrize("streaming", [True, False])
def test_decode_false_leaves_corrupt_images_raw_without_decoding(monkeypatch, streaming):
    """decode=False keeps image columns as {"bytes", "path"} dicts (streaming or materialized),
    never calls features.decode_example, and a corrupt image does not crash iteration."""
    calls = decode_counter(monkeypatch)
    image_ds = _image_dataset()
    loaded = image_ds.to_iterable_dataset() if streaming else image_ds
    _loaded(monkeypatch, loaded)
    rows = list(dataset_rows("org/x", decode=False, streaming=streaming))
    assert calls == []
    assert [rid for rid, _ in rows] == [
        "org/x:default:train:000000000",
        "org/x:default:train:000000001",
    ]
    assert [row for _, row in rows] == [
        {"text": "t0", "img": {"bytes": b"not an image", "path": None}},
        {"text": "t1", "img": {"bytes": b"not an image", "path": None}},
    ]
    only_text = list(dataset_rows("org/x", decode=False, streaming=streaming, columns=["text"]))
    assert calls == []
    assert only_text == [
        ("org/x:default:train:000000000", {"text": "t0"}),
        ("org/x:default:train:000000001", {"text": "t1"}),
    ]


@pytest.mark.parametrize("streaming", [True, False])
def test_decode_false_with_shard_does_not_enter_late_decode(monkeypatch, streaming):
    from saturate import shard_of

    calls = decode_counter(monkeypatch)
    big = Dataset.from_dict({"key": [f"k{i}" for i in range(20)], "text": [f"t{i}" for i in range(20)]})
    loaded = big.to_iterable_dataset() if streaming else big
    _loaded(monkeypatch, loaded)
    rows = list(dataset_rows("org/keys", decode=False, streaming=streaming, shard=(0, 2)))
    assert calls == []  # even with shard=, decode=False never re-enables decoding
    whole = [f"org/keys:default:train:{i:09d}" for i in range(20)]
    assert [rid for rid, _ in rows] == [rid for rid in whole if shard_of(rid, 2) == 0]
    assert rows and all(set(row) == {"key", "text"} for _, row in rows)


def test_decode_false_preserves_limit_columns_revision_and_content_ids(monkeypatch):
    from datasets import Features, Image, Value

    features = Features({"text": Value("string"), "img": Image()})
    made = Dataset.from_dict(
        {"text": ["a", "b", "a"], "img": [{"bytes": b"same", "path": None}] * 3},
        features=features,
    )
    _loaded(monkeypatch, made.to_iterable_dataset())
    rows = list(dataset_rows("org/x", revision="abc", decode=False, columns=["text"], limit=2))
    assert [rid for rid, _ in rows] == [
        "org/x@abc:default:train:000000000",
        "org/x@abc:default:train:000000001",
    ]
    assert [row for _, row in rows] == [{"text": "a"}, {"text": "b"}]

    _loaded(monkeypatch, made.to_iterable_dataset())
    content_rows = list(dataset_rows("org/x", decode=False, ids="content"))
    expected = content_id({"text": "a", "img": {"bytes": b"same", "path": None}})
    assert [rid for rid, _ in content_rows] == [
        expected,
        content_id({"text": "b", "img": {"bytes": b"same", "path": None}}),
        expected,
    ]
    assert content_rows[0][1]["img"] == {"bytes": b"same", "path": None}


def test_decode_false_empty_materialized_dataset_yields_nothing(monkeypatch):
    _loaded(monkeypatch, Dataset.from_dict({"text": []}))
    assert list(dataset_rows("org/x", decode=False, streaming=False)) == []


def test_decode_false_rejected_for_loaded_object_and_non_bool_decode(monkeypatch):
    import datasets

    with pytest.raises(ValueError, match="decode=False only applies"):
        dataset_rows(ds(), decode=False)

    def boom(*a, **k):
        raise AssertionError("load_dataset must not be called")

    monkeypatch.setattr(datasets, "load_dataset", boom)
    bad_decode: Any = "no"
    with pytest.raises(ValueError, match="decode to be a bool"):
        dataset_rows("org/ds", decode=bad_decode)


@pytest.mark.parametrize("known_features", [False, True])
def test_decode_false_works_without_features_or_with_empty_features(monkeypatch, known_features):
    import datasets

    features = datasets.Features({}) if known_features else None
    loaded = datasets.IterableDataset.from_generator(lambda: ({},) * 3, features=features)
    assert bool(loaded.features) is False
    _loaded(monkeypatch, loaded)
    rows = list(dataset_rows("org/x", decode=False))
    assert [rid for rid, _ in rows] == [f"org/x:default:train:{i:09d}" for i in range(3)]
    assert [row for _, row in rows] == [{}, {}, {}]


@pytest.mark.parametrize("known_features", [False, True])
def test_late_shard_decode_works_without_features_or_with_empty_features(monkeypatch, known_features):
    import datasets

    from saturate import shard_of

    calls = decode_counter(monkeypatch)
    features = datasets.Features({}) if known_features else None
    loaded = datasets.IterableDataset.from_generator(lambda: ({},) * 12, features=features)
    _loaded(monkeypatch, loaded)
    whole = list(dataset_rows("org/x"))
    calls.clear()
    got = list(dataset_rows("org/x", shard=(0, 2)))
    assert got == [(rid, row) for rid, row in whole if shard_of(rid, 2) == 0]
    assert got
    assert calls == []


@pytest.mark.parametrize("ids", ["img", ("column", "img")])
@pytest.mark.parametrize("shard", [None, (0, 2)])
@pytest.mark.parametrize("streaming", [True, False])
def test_decoded_media_column_cannot_be_a_row_id(monkeypatch, ids, shard, streaming):
    image_ds = _image_dataset(4)
    loaded = image_ds.to_iterable_dataset() if streaming else image_ds
    _loaded(monkeypatch, loaded)
    with pytest.raises(ValueError, match="cannot use decoded media column 'img' as a row id"):
        list(dataset_rows("org/x", ids=ids, shard=shard, streaming=streaming))
    with pytest.raises(ValueError, match="cannot use decoded media column 'img' as a row id"):
        list(dataset_rows(image_ds, ids=ids, shard=shard))


@pytest.mark.parametrize("ids", ["img", ("column", "img")])
def test_decoded_media_value_without_features_cannot_be_a_row_id(ids):
    from PIL import Image as PILImage

    plain_rows = [{"text": "a", "img": PILImage.new("RGB", (2, 2), (255, 0, 0))}]
    with pytest.raises(ValueError, match="cannot use decoded media column 'img' as a row id"):
        list(dataset_rows(plain_rows, ids=ids))

    nested_rows = [{"text": "a", "img": {"nested": PILImage.new("RGB", (2, 2), (255, 0, 0))}}]
    with pytest.raises(ValueError, match="cannot use decoded media column 'img' as a row id"):
        list(dataset_rows(nested_rows, ids=ids))


@pytest.mark.parametrize("ids", ["meta", ("column", "meta")])
def test_json_feature_scalar_column_remains_valid_row_id_unsharded_and_sharded(monkeypatch, ids):
    from datasets import Features, Json, Value

    from saturate import shard_of

    json_ds = Dataset.from_dict(
        {"text": ["a", "b", "c", "d"], "meta": ["abc", True, 101, "def"]},
        features=Features({"text": Value("string"), "meta": Json()}),
    )
    unsharded = list(dataset_rows(json_ds, ids=ids))
    assert [rid for rid, _ in unsharded] == ["abc", "True", "101", "def"]

    _loaded(monkeypatch, json_ds.to_iterable_dataset())
    sharded_0 = list(dataset_rows("org/x", ids=ids, shard=(0, 2)))
    _loaded(monkeypatch, json_ds.to_iterable_dataset())
    sharded_1 = list(dataset_rows("org/x", ids=ids, shard=(1, 2)))
    assert sharded_0 == [(rid, row) for rid, row in unsharded if shard_of(rid, 2) == 0]
    assert sharded_1 == [(rid, row) for rid, row in unsharded if shard_of(rid, 2) == 1]


@pytest.mark.parametrize("ids", ["img", ("column", "img")])
def test_undecoded_media_column_can_be_a_row_id(monkeypatch, ids):
    from datasets import Features, Image, Value

    raw_dicts = [{"bytes": b"a", "path": None}, {"bytes": b"b", "path": None}]
    undecoded_feature = Dataset.from_dict(
        {"text": ["a", "b"], "img": raw_dicts},
        features=Features({"text": Value("string"), "img": Image(decode=False)}),
    )
    expected = [
        (str({"bytes": b"a", "path": None}), {"text": "a", "img": raw_dicts[0]}),
        (str({"bytes": b"b", "path": None}), {"text": "b", "img": raw_dicts[1]}),
    ]
    assert list(dataset_rows(undecoded_feature, ids=ids)) == expected

    decoded_feature = Dataset.from_dict(
        {"text": ["a", "b"], "img": raw_dicts},
        features=Features({"text": Value("string"), "img": Image()}),
    )
    _loaded(monkeypatch, decoded_feature.to_iterable_dataset())
    assert list(dataset_rows("org/x", decode=False, ids=ids)) == expected


def test_empty_and_transformed_datasets_shard():
    """An empty Dataset shards to no rows, though to_iterable_dataset cannot make one shard from
    zero rows. A Dataset with a transform shards without NotImplementedError."""
    empty = Dataset.from_dict({"text": []})
    assert list(dataset_rows(empty, shard=(0, 1))) == []

    def shout(batch):
        return {"text": [t.upper() for t in batch["text"]]}

    shouted = list(dataset_rows(ds().with_transform(shout), columns=["text"], shard=(0, 1)))
    assert [row["text"] for _, row in shouted] == ["ALPHA", "BETA", "GAMMA", "ALPHA"]


def _loaded(monkeypatch, dataset):
    """dataset_rows("org/x") loads `dataset`, as if load_dataset had fetched it."""
    import datasets

    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **kw: dataset)


def test_a_sharded_load_decodes_only_the_selected_columns(monkeypatch):
    """With shard=, the late decode reads only the columns= columns: an unreadable image in a
    column left out does not raise UnidentifiedImageError, as in the unsharded run."""
    import datasets

    features = datasets.Features({"text": datasets.Value("string"), "img": datasets.Image()})
    bad = Dataset.from_dict(
        {"text": ["a", "b"], "img": [{"bytes": b"not an image", "path": None}] * 2}, features=features
    )
    for loaded in (bad, bad.to_iterable_dataset()):  # streaming=False, streaming=True
        _loaded(monkeypatch, loaded)
        rows = list(dataset_rows("org/x", columns=["text"], shard=(0, 1), streaming=loaded is not bad))
        assert [row for _, row in rows] == [{"text": "a"}, {"text": "b"}]


def test_a_sharded_load_without_known_features_is_selected_after_reading(monkeypatch):
    """A JSON or CSV repo without dataset_info loads with features=None, and decode(False)
    raises for it. Such rows have nothing to decode late, so they are read and selected."""
    from datasets import IterableDataset

    from saturate import shard_of

    untyped = IterableDataset.from_generator(lambda: ({"key": f"k{i}"} for i in range(20)))
    assert untyped.features is None
    _loaded(monkeypatch, untyped)
    whole = list(dataset_rows("org/x"))
    assert list(dataset_rows("org/x", shard=(1, 3))) == [(i, r) for i, r in whole if shard_of(i, 3) == 1]


def test_a_sharded_empty_load_yields_nothing(monkeypatch):
    """streaming=False with shard= on an empty dataset yields nothing; it does not raise
    "Unable to shard a dataset of size 0"."""
    _loaded(monkeypatch, Dataset.from_dict({"key": []}))
    assert list(dataset_rows("org/x", streaming=False, shard=(0, 4))) == []


def test_a_shard_that_is_not_a_pair_raises_a_clear_error():
    from saturate.source import check_shard

    bad_shards: list[Any] = [3, (1, 2, 3), None]  # wrong on purpose
    for bad in bad_shards:
        with pytest.raises(TypeError, match="pair of ints"):
            check_shard(bad)


def test_dataset_rows_preserves_custom_mapping_in_ids_callback():
    """Callable ids= receives the original Mapping object without plain-dict coercion."""
    from multidict import CIMultiDict

    examples = [CIMultiDict([("ID", "first"), ("text", "a")]), CIMultiDict([("ID", "second"), ("text", "b")])]
    got = list(dataset_rows(examples, ids=lambda ex: ex.get("id", "missing")))
    assert [rid for rid, _ in got] == ["first", "second"]
    assert all(type(row) is dict for _, row in got)


class _StatefulId:
    def __init__(self, first: str, later: str):
        self.first, self.later, self.calls = first, later, 0

    def __str__(self) -> str:
        self.calls += 1
        return self.first if self.calls == 1 else self.later


def test_a_stateful_str_id_is_converted_exactly_once(tmp_path):
    page = tmp_path / "page.bin"
    page.write_bytes(b"x")

    def check(make_rows):
        obj = _StatefulId("row-a", "row-b")
        ((rid, _),) = list(make_rows(obj))
        assert (rid, obj.calls) == ("row-a", 1)

    check(lambda obj: stream([(obj, {"x": 1})]))
    check(lambda obj: stream([{"x": 1}], id_fn=lambda row: obj))
    check(lambda obj: stream([{"k": obj}], id_key="k"))
    check(lambda obj: dataset_rows([{"id": obj}], ids="id"))
    check(lambda obj: dataset_rows([{"x": 1}], ids=lambda ex: obj))
    check(lambda obj: bucket_rows(f"{page}", ids=lambda path: obj))
    for make_rows in (
        lambda obj: dataset_rows([{"x": 1}], ids=lambda ex: obj),
        lambda obj: bucket_rows(f"{page}", ids=lambda path: obj),
    ):
        empty = _StatefulId("", "row-b")
        with pytest.raises(ValueError, match="produced no id"):
            list(make_rows(empty))
        assert empty.calls == 1


@given(st.text(), st.integers(1, 64))
def test_shard_of_is_deterministic_and_in_range(row_id, world):
    got = shard_of(row_id, world)
    assert got == shard_of(row_id, world)
    assert 0 <= got < world


@given(st.lists(st.text(), min_size=1, max_size=20), st.integers(1, 16))
def test_shard_of_assigns_each_id_regardless_of_order(ids, world):
    forward = {i: shard_of(i, world) for i in ids}
    backward = {i: shard_of(i, world) for i in reversed(ids)}
    assert forward == backward
    assert set(forward.values()) <= set(range(world))


@given(st.integers(1, 32))
def test_shard_of_spreads_ids_over_shards(world):
    assert {shard_of(f"row-{i}", world) for i in range(world * 8)} == set(range(world))


json_scalars = st.none() | st.booleans() | st.integers(-1000, 1000) | st.text()
json_scalars = json_scalars | st.floats(allow_nan=True, allow_infinity=True)
json_values = st.recursive(
    json_scalars,
    lambda children: st.lists(children, max_size=4) | st.dictionaries(st.text(), children, max_size=4),
    max_leaves=8,
)
json_rows = st.dictionaries(st.text(), json_values, max_size=6)
GOLDEN_IDS = [
    ({"x": -0.0}, "7e5e8791c353c0a1"),
    ({"x": 0.0}, "912c2febd32f92d9"),
    ({"x": float("nan")}, "615c4d5a772767f8"),
    ({"text": "row 7"}, "0e88386f40ff2287"),
    ({"text": "café", "counts": {1: "v"}, "parts": ("a", ["b", {"z": 2.5, "n": None}])}, "88ce69600839bfa0"),
]


@given(json_rows)
def test_content_id_is_deterministic_and_key_order_independent(row):
    reordered = dict(reversed(list(row.items())))
    assert content_id(row) == content_id(reordered) == content_id(row)


def _canonical(row):
    return json.dumps(row, sort_keys=True)


@given(json_rows, json_rows)
def test_content_id_distinguishes_distinct_json_values(left, right):
    if _canonical(left) != _canonical(right):
        assert content_id(left) != content_id(right)


@given(st.dictionaries(st.text(), st.binary(max_size=8), min_size=1, max_size=3))
def test_content_id_hashes_bytes_by_content_in_any_buffer_type(parts):
    as_bytearray = {k: bytearray(v) for k, v in reversed(list(parts.items()))}
    assert content_id(parts) == content_id(as_bytearray)


@given(st.integers(0, len(GOLDEN_IDS) - 1))
def test_content_id_preserves_golden_ids(index):
    row, expected = GOLDEN_IDS[index]
    assert content_id(row) == expected


def test_content_id_refuses_unpaired_surrogates():
    for row in ({"text": "\ud800"}, {"\udfff": 1}, {"text": "\ud800", "bytes": b"x"}):
        with pytest.raises(UnicodeEncodeError):
            content_id(row)


def test_dataset_rows_limit_never_pulls_past_limit(monkeypatch):
    """dataset_rows(limit=N) stops before pulling/decoding row N, including limit=0."""

    class _ExplodingIterable:
        def __init__(self, fail_at: int):
            self.fail_at = fail_at
            self.pulled = 0

        def __iter__(self):
            for i in range(self.fail_at + 2):
                self.pulled += 1
                if i >= self.fail_at:
                    raise AssertionError(f"pulled row {i} beyond limit={self.fail_at}")
                yield {"text": f"row-{i}"}

    for lim in (0, 1, 2):
        src = _ExplodingIterable(fail_at=lim)
        got = list(dataset_rows(src, limit=lim))
        assert len(got) == lim
        assert src.pulled == lim

    # Also verify the late-decoding sharded path (`_iter_decoding_late`) never pulls row `limit`.
    from datasets import Features, Value

    class _LateIterable:
        features = Features({"text": Value("string")})
        info = type("Info", (), {"config_name": "default"})()

        def __init__(self, fail_at: int):
            self.fail_at = fail_at
            self.pulled = 0

        def decode(self, flag: bool):
            assert flag is False
            return self

        def __iter__(self):
            for i in range(self.fail_at + 2):
                self.pulled += 1
                if i >= self.fail_at:
                    raise AssertionError(f"late-decode pulled row {i} beyond limit={self.fail_at}")
                yield {"text": f"row-{i}"}

    import datasets as ds_mod

    for lim in (0, 1, 2):
        late = _LateIterable(fail_at=lim)
        monkeypatch.setattr(ds_mod, "load_dataset", lambda *a, _l=late, **k: _l)
        got = list(dataset_rows("org/fake", limit=lim, shard=(0, 2)))
        assert late.pulled == lim
        assert len(got) <= lim

    # Limits larger than sys.maxsize remain valid for finite datasets (no islice ValueError).
    import sys

    assert len(list(dataset_rows([{"text": "a"}, {"text": "b"}], limit=sys.maxsize + 100))) == 2


def test_skip_done_accepts_path_and_preserves_pathlike_resumable_precedence(tmp_path):
    from saturate import ParquetSink, Stats, skip_done

    out = tmp_path / "done_out"
    sink = ParquetSink(out, {"v": int}, flush_every=1)
    sink.append({"id": "r1", "v": 1})
    sink.append({"id": "r_err", "error": "http 422"})
    rows = [("r1", {"x": 1}), ("r_err", {"x": 2}), ("r2", {"x": 3})]

    st = Stats()
    assert list(skip_done(rows, out, stats=st)) == [("r2", {"x": 3})]
    assert (st.rows_done_prior, st.rows_errored_prior) == (2, 1)

    st_retry = Stats()
    assert list(skip_done(rows, out, retry_errors=True, stats=st_retry)) == [
        ("r_err", {"x": 2}),
        ("r2", {"x": 3}),
    ]
    assert (st_retry.rows_done_prior, st_retry.rows_errored_prior) == (1, 0)

    # A custom sink implementing BOTH existing_ids() and __fspath__() must use its own existing_ids().
    class HybridSink:
        def __fspath__(self) -> str:
            return str(out)  # ParquetSink at `out` only has r1/r_err, not r2!

        def existing_ids(self, retry_errors: bool = False) -> set[str]:
            return {"r2"}

    assert list(skip_done(rows, HybridSink())) == [("r1", {"x": 1}), ("r_err", {"x": 2})]


def test_source_ids_reject_lone_surrogates_upfront(tmp_path):
    """Lone-surrogate IDs fail upfront at the source boundary under default shard=(0, 1)."""
    bad = "bad\ud800id"
    page = tmp_path / "p.txt"
    page.write_bytes(b"ok")

    for make_rows in (
        lambda: list(stream([(bad, {"x": 1})])),
        lambda: list(stream([{"k": bad}], id_key="k")),
        lambda: list(stream([{"x": 1}], id_fn=lambda _r: bad)),
        lambda: list(dataset_rows([{"k": bad}], ids=("column", "k"))),
        lambda: list(dataset_rows([{"x": 1}], ids=lambda _r: bad)),
        lambda: list(bucket_rows(f"{page}", ids=lambda _p: bad, read=False)),
    ):
        with pytest.raises(ValueError, match="UTF-8"):
            make_rows()
