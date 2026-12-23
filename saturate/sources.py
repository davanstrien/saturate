"""HF dataset -> (id, row) stream: the input half of "dataset in, endpoint out".

Streaming by default. `load_dataset(streaming=True)` runs at local-SSD
speed for exactly this access pattern — one sequential pass, no shuffle, no
epochs (persistent file cache, bundled resolution, prefetching:
hf.co/blog/streaming-datasets) — and materializing a large input can exhaust
a Job's local disk, so materializing is never the default. `streaming=False`
stays one flag away for small datasets and repeated local runs.

Ids are a trust contract, not an enforced policy: whichever strategy (or
callable) produces them, the caller is asserting uniqueness within the output
and stability across resume — the pump trusts what it is handed, and
downstream resume/dedup are only as good as that promise (CONTRACT §2).
The one thing this module enforces is loudness: a strategy that produces no
id (None/empty) raises instead of silently colliding rows on "None".

All three sources (`dataset_rows`, `parquet_rows`, `bucket_rows`) return a
`Rows` handle and take `shard=(rank, world)` (or accept pushdown from
`pump(shard=...)`) to select rows of that shard as early as they can: before
an object is fetched, before an example is decoded.

`dataset_rows` needs `datasets` (the [hf] extra), `parquet_rows` needs only
`pyarrow` + `fsspec`, and `bucket_rows` needs only `fsspec`; all heavy imports
are lazy so the core never pays.
"""

from __future__ import annotations

import inspect
import itertools
import json
import os
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar, overload

from saturate.source import _string_id, check_shard, content_id, rolling_map, shard_of

if TYPE_CHECKING:
    import pyarrow as pa

    from saturate.sink import ArrowSchemaLike

_RowT = TypeVar("_RowT", bound=Mapping[str, Any])
_IdsStrategy = str | tuple[Literal["column"], str] | Callable[[Any], object]
_RowsFactory = Callable[
    [tuple[int, int] | None, AbstractSet[str] | None, Callable[[str], None] | None],
    Iterator[tuple[str, dict[str, Any]]],
]
_NO_ATTR = object()


def _hf_features_map(
    metadata: dict[bytes, bytes] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Return `(parsed_hf_dict, info_features_dict)` from Arrow schema metadata, or `(None, None)`."""
    if metadata is None or b"huggingface" not in metadata:
        return None, None
    try:
        parsed = json.loads(metadata[b"huggingface"].decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None, None
    if isinstance(parsed, dict):
        info = parsed.get("info")
        if isinstance(info, dict) and isinstance(info.get("features"), dict):
            return parsed, info["features"]
    return None, None


def _filter_hf_metadata(
    metadata: dict[bytes, bytes] | None,
    keep_cols: AbstractSet[str],
    extra_metadata: dict[bytes, bytes] | None = None,
    extra_cols: AbstractSet[str] = frozenset(),
) -> dict[bytes, bytes] | None:
    """Filter `b"huggingface"` `info.features` to retained columns (and optionally merge added
    columns' HF features) while preserving all other Arrow schema metadata keys unchanged."""
    if metadata is None and extra_metadata is None:
        return None
    out: dict[bytes, bytes] = dict(extra_metadata) if extra_metadata is not None else {}
    if metadata is not None:
        out.update(metadata)
    base_hf, base_feats = _hf_features_map(metadata)
    extra_hf, extra_feats = _hf_features_map(extra_metadata)
    if base_hf is not None and base_feats is not None:
        merged = {k: v for k, v in base_feats.items() if k in keep_cols}
        if extra_feats is not None:
            merged.update({k: v for k, v in extra_feats.items() if k in extra_cols})
        base_hf["info"]["features"] = merged
        out[b"huggingface"] = json.dumps(base_hf).encode("utf-8")
    elif extra_hf is not None and extra_feats is not None:
        extra_hf["info"]["features"] = {k: v for k, v in extra_feats.items() if k in extra_cols}
        out[b"huggingface"] = json.dumps(extra_hf).encode("utf-8")
    return out or None


def _check_added_name(name: object) -> str:
    if not isinstance(name, str) or not name:
        raise ValueError(f"schema_with(): column names must be non-empty strings, got {name!r}")
    if name == "id":
        raise ValueError("schema_with(): 'id' is reserved — saturate adds 'id' automatically in ParquetSink")
    if name == "error":
        raise ValueError(
            "schema_with(): 'error' is reserved — failures are written to "
            "__saturate/errors/*.jsonl (read them with read_errors())"
        )
    return name


def _resolve_additions(
    pa_mod: Any,
    additions: Mapping[str, type | pa.DataType] | pa.Schema | ArrowSchemaLike,
) -> tuple[list[pa.Field], dict[bytes, bytes] | None]:
    """Validate and resolve `Rows.schema_with(additions)` into `(fields, metadata)`."""
    schema: pa.Schema | None = None
    if isinstance(additions, pa_mod.Schema):
        schema = additions
    elif (arrow := getattr(additions, "arrow_schema", _NO_ATTR)) is not _NO_ATTR:
        if not isinstance(arrow, pa_mod.Schema):
            raise TypeError(
                "schema_with(): additions must be a dict shorthand ({'text': str}), pyarrow.Schema, "
                "or object with .arrow_schema returning a pyarrow.Schema (e.g. datasets.Features), "
                f"got {type(additions).__name__} with .arrow_schema={type(arrow).__name__}"
            )
        schema = arrow

    if schema is not None:
        names = schema.names
        dups = sorted({name for name in names if names.count(name) > 1})
        if dups:
            raise ValueError(f"schema_with(): duplicate field names in additions: {dups}")
        for name in names:
            _check_added_name(name)
        return list(schema), schema.metadata

    if isinstance(additions, Mapping):
        from saturate.sink import _shorthand_arrow_type

        return [
            pa_mod.field(
                _check_added_name(name),
                _shorthand_arrow_type(name, val, owner="schema_with()"),
                nullable=True,
            )
            for name, val in additions.items()
        ], None

    raise TypeError(
        "schema_with(): additions must be a dict shorthand ({'text': str}), pyarrow.Schema, "
        f"or object with .arrow_schema (e.g. datasets.Features), got {type(additions).__name__}"
    )


class Rows:
    """Iterable of `(id, row)` pairs with lazy Arrow schema metadata and `pump()` pushdown."""

    def __init__(
        self,
        factory: _RowsFactory,
        *,
        arrow_schema: pa.Schema | Callable[[], pa.Schema | None] | None = None,
        schema_issue: str | None = None,
        shard: tuple[int, int] | None = None,
    ) -> None:
        self._factory = factory
        self._schema_or_fn = arrow_schema
        self._schema_loaded = not callable(arrow_schema)
        self._arrow_schema: pa.Schema | None = None if callable(arrow_schema) else arrow_schema
        self._schema_issue = schema_issue
        self._shard = shard

    @classmethod
    def from_iterable(
        cls,
        iterable: Iterable[tuple[object, Mapping[str, Any]]],
        *,
        arrow_schema: pa.Schema | Callable[[], pa.Schema | None] | None = None,
    ) -> Rows:
        """Wrap any iterable of `(id, row)` pairs as a `Rows` source with optional Arrow schema."""

        def _factory(
            eff_shard: tuple[int, int] | None,
            _skip: AbstractSet[str] | None,
            _on_skip: Callable[[str], None] | None,
        ) -> Iterator[tuple[str, dict[str, Any]]]:
            for item in iterable:
                if not (isinstance(item, tuple) and len(item) == 2):
                    raise TypeError(
                        f"Rows.from_iterable() expects (id, dict) pairs, got {type(item).__name__}"
                    )
                raw_id, raw_row = item
                if not isinstance(raw_row, Mapping):
                    raise TypeError(f"row in (id, row) tuple must be dict, got {type(raw_row).__name__}")
                rid = _string_id(raw_id)
                if eff_shard is not None and shard_of(rid, eff_shard[1]) != eff_shard[0]:
                    continue
                yield rid, (raw_row if isinstance(raw_row, dict) else dict(raw_row))

        return cls(_factory, arrow_schema=arrow_schema)

    def __iter__(self) -> Iterator[tuple[str, dict[str, Any]]]:
        return self._factory(self._shard, None, None)

    @property
    def arrow_schema(self) -> pa.Schema | None:
        """Payload Arrow schema of the yielded `row` dicts (lazy; `None` if unknown)."""
        if not self._schema_loaded:
            assert callable(self._schema_or_fn)
            self._arrow_schema = self._schema_or_fn()
            self._schema_loaded = True
        return self._arrow_schema

    def _check_pushdown_shard(self, shard: tuple[int, int] | None) -> tuple[int, int] | None:
        if shard is not None:
            shard = check_shard(shard)
            if self._shard is not None and self._shard != shard:
                raise ValueError(
                    "shard= was passed to both the source helper and pump() with different values; "
                    "pass shard= once on pump()"
                )
        return shard if shard is not None else self._shard

    def _pushdown(
        self,
        *,
        shard: tuple[int, int] | None = None,
        skip: AbstractSet[str] | None = None,
        on_skip: Callable[[str], None] | None = None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        eff_shard = self._check_pushdown_shard(shard)
        return self._factory(eff_shard, skip, on_skip)

    def schema_with(
        self,
        additions: Mapping[str, type | pa.DataType] | pa.Schema | ArrowSchemaLike,
    ) -> pa.Schema:
        """Return a new `pyarrow.Schema` extending this source's payload schema with `additions`
        (payload fields only; `ParquetSink` adds canonical `id: string` automatically)."""
        if self._schema_issue is not None:
            raise ValueError(self._schema_issue)
        base = self.arrow_schema
        if base is None:
            raise ValueError(
                "cannot derive schema with schema_with(): this source has no known Arrow schema "
                "(e.g. streaming JSON/CSV without dataset_info features); pass an explicit schema "
                "to ParquetSink(...)"
            )
        if "id" in base.names:
            raise ValueError(
                "source schema contains an 'id' column; pass ids=('column', 'id') to consume it "
                "as row identity, or omit it via columns=[...]"
            )
        if "error" in base.names:
            raise ValueError("source schema contains a reserved 'error' column; omit it via columns=[...]")

        import pyarrow as pa

        add_fields, add_meta = _resolve_additions(pa, additions)
        base_names = set(base.names)
        dups = [f.name for f in add_fields if f.name in base_names]
        if dups:
            raise ValueError(f"schema_with(): column(s) {dups} already exist in the source schema")
        add_names = {f.name for f in add_fields}
        metadata = _filter_hf_metadata(
            base.metadata,
            base_names,
            extra_metadata=add_meta,
            extra_cols=add_names,
        )
        result = pa.schema([*base, *add_fields], metadata=metadata)
        from saturate.schema import validate_parquet_schema

        validate_parquet_schema(result, exc_type=ValueError, prefix="schema_with(): ")
        return result


def _column_id_name(ids: Any) -> str | None:
    """The column an `ids` strategy reads, or None for index, content and callable ids.
    A tuple id strategy must be `("column", non_empty_column_name)`."""
    if isinstance(ids, tuple):
        if not (len(ids) == 2 and ids[0] == "column" and isinstance(ids[1], str) and ids[1] != ""):
            raise ValueError(f"ids tuple must be ('column', non_empty_column_name), got {ids!r}")
        return ids[1]
    if isinstance(ids, str) and ids not in ("index", "content"):
        return ids
    return None


def _has_decodable_feature(feature: Any, *, include_json: bool = True) -> bool:
    """True when a `datasets` feature has `decode=True` (media types, and optionally `Json`)."""
    if getattr(feature, "decode", False) and (include_json or type(feature).__name__ != "Json"):
        return True
    if isinstance(feature, Mapping):
        return any(_has_decodable_feature(v, include_json=include_json) for v in feature.values())
    if isinstance(feature, (list, tuple)):
        return any(_has_decodable_feature(v, include_json=include_json) for v in feature)
    inner = getattr(feature, "feature", None)
    return _has_decodable_feature(inner, include_json=include_json) if inner is not None else False


def _is_decoded_media_value(value: Any) -> bool:
    """True for decoded media objects (PIL images, audio/video decoders, decoded audio dicts)
    whose str() is a memory address or unstable representation."""
    if isinstance(value, (str, int, float, bool, bytes)):
        return False
    pil_image = sys.modules.get("PIL.Image")
    if pil_image is not None and isinstance(value, pil_image.Image):
        return True
    if isinstance(value, Mapping):
        return {"array", "sampling_rate"} <= value.keys() or any(
            _is_decoded_media_value(v) for v in value.values()
        )
    if type(value).__module__.startswith(("torchcodec.", "datasets.features._torchcodec", "pdfplumber.")):
        return True
    if isinstance(value, (list, tuple)):
        return any(_is_decoded_media_value(v) for v in value)
    return False


def _index_id_prefix(repo: str | None, revision: str | None, config: str | None, split: str) -> str:
    """What names the data an index id points into: `{repo}[@{revision}]:{config}:{split}`,
    leaving out the parts that are not known."""
    parts = []
    if repo is not None:
        parts.append(f"{repo}@{revision}" if revision is not None and revision != "" else repo)
    if config is not None and config != "":
        parts.append(config)
    parts.append(split)
    return ":".join(parts)


def _row_id(
    ids: _IdsStrategy,
    example: Mapping[str, Any],
    row: dict[str, Any] | None,
    i: int,
    prefix: str,
) -> str:
    """The id of example `i` under the `ids` strategy. `row` (the yielded row) is needed only
    for ids="content"."""
    column_name: str | None = None
    if callable(ids):
        rid = ids(example)
    elif isinstance(ids, tuple):
        column_name = ids[1]
        rid = example[column_name]
    elif ids == "index":
        rid = f"{prefix}:{i:09d}"
    elif ids == "content":
        content_row = row if row is not None else (example if isinstance(example, dict) else dict(example))
        rid = content_id(content_row)
    else:
        column_name = ids
        rid = example[column_name]
    if column_name is not None and _is_decoded_media_value(rid):
        raise ValueError(
            f"cannot use decoded media column {column_name!r} as a row id — use ids='index', "
            "ids='content' with decode=False, or a scalar key column"
        )
    if rid is None:
        raise ValueError(
            f"id strategy produced no id ({rid!r}) at row {i} — refusing to "
            'collide rows on "None"/""; fix the callable/column or use ids="index"'
        )
    rid = str(rid)  # once: a stateful __str__ cannot pass the check and then emit another id
    if rid == "":
        raise ValueError(
            f"id strategy produced no id ({rid!r}) at row {i} — refusing to "
            'collide rows on "None"/""; fix the callable/column or use ids="index"'
        )
    try:
        rid.encode("utf-8")
    except UnicodeEncodeError as e:
        raise ValueError(
            f"id strategy produced invalid UTF-8 id ({rid!r}) at row {i} — "
            "every row needs a valid UTF-8 id (CONTRACT §2)"
        ) from e
    return rid


def _restrict_payload_schema(
    base: Any,
    payload_columns: list[str] | None,
    consume_id: bool,
) -> pa.Schema | None:
    """Restrict an Arrow schema to retained payload columns, stripping consumed `"id"` and
    filtering `b"huggingface"` metadata to retained columns."""
    import pyarrow as pa

    if not isinstance(base, pa.Schema):
        return None
    if payload_columns is not None:
        if any(c not in base.names for c in payload_columns):
            return None
        out_cols = payload_columns
    else:
        out_cols = [n for n in base.names if not (consume_id and n == "id")]
    return pa.schema(
        [base.field(n) for n in out_cols],
        metadata=_filter_hf_metadata(base.metadata, set(out_cols)),
    )


@overload
def dataset_rows(
    dataset: str,
    config: str | None = None,
    split: str = "train",
    *,
    columns: list[str] | None = None,
    limit: int | None = None,
    streaming: bool = True,
    decode: bool = True,
    revision: str | None = None,
    ids: str | tuple[Literal["column"], str] | Callable[[dict[str, Any]], object] = "index",
    token: str | None = None,
    shard: tuple[int, int] | None = None,
) -> Rows: ...


@overload
def dataset_rows(
    dataset: Iterable[_RowT],
    config: str | None = None,
    split: str = "train",
    *,
    columns: list[str] | None = None,
    limit: int | None = None,
    streaming: bool = True,
    decode: bool = True,
    revision: str | None = None,
    ids: str | tuple[Literal["column"], str] | Callable[[_RowT], object] = "index",
    token: str | None = None,
    shard: tuple[int, int] | None = None,
) -> Rows: ...


def dataset_rows(
    dataset: str | Iterable[Mapping[str, Any]],
    config: str | None = None,
    split: str = "train",
    *,
    columns: list[str] | None = None,
    limit: int | None = None,
    streaming: bool = True,
    decode: bool = True,
    revision: str | None = None,
    ids: _IdsStrategy = "index",
    token: str | None = None,
    shard: tuple[int, int] | None = None,
) -> Rows:
    """Rows from a Hub dataset (repo id) or an already-loaded
    Dataset/IterableDataset object (pass your own for custom loading; tests do).
    `revision` and `token` apply only to repo-id loading — passing them with an
    already-loaded object raises (they could not take effect, and a silent
    no-op on `revision` would quietly void the index ids below). `decode=False`
    likewise applies only to repo-id loading: for an already-loaded
    `IterableDataset` call `ds.decode(False)`, or for a materialized `Dataset`
    cast media columns with `decode=False` (or call
    `ds.to_iterable_dataset().decode(False)`) before passing it in.

    ids — a default per workload, never an enforced approach:
    "index" (default) — the row's position, prefixed with what names the data:
    `{repo}[@{revision}]:{config}:{split}:{i:09d}`, e.g.
    "org/books:en:train:000000012". Two configs, splits or datasets written to
    one output never share an id. The revision is part of the id only when
    you pin one: a position names the same row only within one snapshot, so a
    new pin re-runs every row, while an unpinned run follows the branch and
    trusts that rows were not reordered. For an already-loaded object the
    prefix is `{config}:{split}` from the arguments you pass (`{split}` alone
    without `config`); feed several loaded objects into one output with a
    column or callable id instead. Cheap and safe for any column type (images, audio).
    "content" — order-independent content hash via `content_id` over the
    *yielded* row (after `columns` filtering). Raw bytes hash by content: an
    Image or Audio column loaded with `decode=False` yields {"bytes", "path"}
    and works. A decoded value (PIL image, audio array) is refused; drop it
    with `columns` or load the column undecoded. Dedups identical rows.
    A column name — a natural key, looked up on the FULL example, so the id
    column does not need to be in `columns`. Column ids must be stable scalar
    keys: a decoded media column (an Image or Audio feature when `decode=True`)
    is refused, because a decoded value's str() is a memory address.
    `ids=("column", name)` is the explicit column form, for an id column
    literally named "index" or "content" (which the bare strings select as
    strategies); the tuple must be `("column", non_empty_name)`. When the
    column name is `"id"`, it is consumed as the row identity and omitted from
    yielded `row` dicts and `rows.arrow_schema` whether `"id"` is in `columns`
    or omitted.
    A callable `example -> id` — your own scheme, also given the full
    example, trusted as-is (must return something non-empty).

    `columns` selects a subset into the yielded row (slims what flows
    downstream; also how ids="content" leaves out a decoded column).
    `decode=False` (repo ids only) leaves image/audio columns undecoded as raw
    {"bytes", "path"} dicts instead of decoding them to PIL images or arrays.
    Pair it with `columns` to avoid materialising unused media, with
    `ids="content"` over raw bytes, or with `pump(order=...)` so a buffering
    window holds raw dicts rather than decoded images. With `decode=False` no
    example is decoded (not even late for `shard=`); limit, columns and id
    prefix/revision handling are unchanged.
    `limit` stops after the first `limit` rows of the dataset (before sharding,
    so K shards with one limit cover those rows between them). Known issue: on a Hub
    Parquet repo, a process that exits soon after `limit` stops a stream can abort or
    hang during interpreter exit, after pump has returned (see the README).

    `shard=(rank, world)` yields only the rows whose id belongs to that shard
    (`shard_of`, CONTRACT §2). When `dataset` is a repo id and the id is an
    index or a column, an example of another shard is skipped before it is
    decoded (images, audio); with `decode=False` nothing is decoded at all.
    Passing `shard=` once on `pump()` pushes it down automatically.
    """
    if shard is not None:
        shard = check_shard(shard)
    if not isinstance(decode, bool):
        raise ValueError(f"dataset_rows() requires decode to be a bool, got {decode!r}")
    column_id = _column_id_name(ids)  # validates ("column", name) tuples before loading
    consume_id = column_id == "id"
    payload_columns = (
        list(dict.fromkeys(c for c in columns if not (consume_id and c == "id")))
        if columns is not None
        else None
    )
    repo = None
    if isinstance(dataset, str):
        try:
            from datasets import load_dataset
        except ImportError as e:  # pragma: no cover
            raise ImportError("dataset_rows() needs the `datasets` package — install saturate[hf]") from e
        repo = dataset
        dataset = load_dataset(
            repo,
            name=config,
            split=split,
            streaming=streaming,
            revision=revision,
            token=token,
        )
        prefix = _index_id_prefix(repo, revision, config or dataset.info.config_name or "default", split)
    elif revision is not None or token is not None:
        raise ValueError(
            "revision=/token= only apply when `dataset` is a repo id string; "
            "with an already-loaded dataset they cannot take effect (and a "
            "silently ignored revision would void the index ids)"
        )
    elif not decode:
        raise ValueError(
            "decode=False only applies when `dataset` is a repo id string; for an "
            "already-loaded IterableDataset call `ds.decode(False)`, or for a materialized "
            "Dataset cast media columns with `decode=False` (or convert with "
            "`ds.to_iterable_dataset().decode(False)`) instead"
        )
    else:
        prefix = _index_id_prefix(None, None, config, split)

    # Capture features BEFORE select_columns() and BEFORE decode(False) so column order and
    # Image/Audio(decode=True) metadata survive for rows.schema_with(...).
    pre_decode_features = getattr(dataset, "features", None)

    if columns is not None and not callable(ids):
        # column pushdown: select BEFORE iterating so unused features are
        # neither downloaded nor decoded (embedding the text column of an
        # image-bearing dataset would otherwise decode every image, and need Pillow).
        # A column-name id joins the selection; callable ids see the full
        # example, so no pushdown there. An object passed in without
        # select_columns is iterated whole.
        keep = set(columns) | ({column_id} if column_id is not None else set())
        select_columns = getattr(dataset, "select_columns", None)
        if keep and callable(select_columns):
            try:
                dataset = select_columns(sorted(keep))
            except Exception:
                pass  # unknown names surface naturally at first iteration

    empty_decoded_ds = False
    if repo is not None and not decode:
        from datasets import Dataset, IterableDataset

        if isinstance(dataset, Dataset):  # streaming=False: Dataset has no .decode(False)
            if len(dataset) == 0:  # to_iterable_dataset() cannot convert an empty Dataset
                empty_decoded_ds = True
            else:
                dataset = dataset.to_iterable_dataset()
        if (
            not empty_decoded_ds
            and isinstance(dataset, IterableDataset)
            and getattr(dataset, "features", None)
        ):
            dataset = dataset.decode(False)
    if decode and column_id is not None:
        features = getattr(dataset, "features", None)
        if (
            features
            and column_id in features
            and _has_decodable_feature(features[column_id], include_json=False)
        ):
            raise ValueError(
                f"cannot use decoded media column {column_id!r} as a row id — use ids='index', "
                "ids='content' with decode=False, or a scalar key column"
            )

    schema_issue: str | None = None
    arrow_schema_fn: Callable[[], pa.Schema | None] | None = None
    if (
        pre_decode_features is not None
        and inspect.getattr_static(pre_decode_features, "arrow_schema", _NO_ATTR) is not _NO_ATTR
    ):
        missing_cols = (
            [col for col in payload_columns if col not in pre_decode_features]
            if payload_columns is not None
            else []
        )
        if missing_cols:
            schema_issue = (
                f"column(s) {missing_cols} not found in dataset (available: {list(pre_decode_features)})"
            )
        else:
            retained = (
                payload_columns
                if payload_columns is not None
                else [k for k in pre_decode_features if not (consume_id and k == "id")]
            )
            if decode:
                bad = [
                    col
                    for col in retained
                    if col in pre_decode_features and _has_decodable_feature(pre_decode_features[col])
                ]
                if bad:
                    schema_issue = (
                        f"column(s) {bad} hold decoded media/Json values that cannot be written directly "
                        "to Parquet; pass decode=False (for Image/Audio/Video/Pdf) or select only "
                        "Parquet-compatible columns via columns=[...]"
                    )

        def _features_schema() -> pa.Schema | None:
            return _restrict_payload_schema(pre_decode_features.arrow_schema, payload_columns, consume_id)

        arrow_schema_fn = _features_schema

    def _factory(
        eff_shard: tuple[int, int] | None,
        skip: AbstractSet[str] | None,
        on_skip: Callable[[str], None] | None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        if empty_decoded_ds:
            return iter(())
        # Decoding only kept/unskipped examples needs the id before decode (index or column),
        # a dataset loaded here (nothing upstream decoded it), known features, and decode=True.
        if (
            decode
            and (eff_shard is not None or bool(skip))
            and repo is not None
            and not callable(ids)
            and ids != "content"
            and getattr(dataset, "features", None)
        ):
            from datasets import Dataset

            ds_iter: Any = dataset
            if isinstance(ds_iter, Dataset):  # streaming=False
                if len(ds_iter) == 0:  # to_iterable_dataset() cannot shard an empty Dataset
                    return iter(())
                ds_iter = ds_iter.to_iterable_dataset()
            return _iter_decoding_late(
                ds_iter,
                repo,
                token,
                ids,
                payload_columns,
                consume_id,
                limit,
                prefix,
                eff_shard,
                skip,
                on_skip,
            )
        return _iter_dataset(dataset, ids, payload_columns, consume_id, limit, prefix, eff_shard)

    return Rows(_factory, arrow_schema=arrow_schema_fn, schema_issue=schema_issue, shard=shard)


def _extract_row(ex: Mapping[str, Any], columns: list[str] | None, consume_id: bool) -> dict[str, Any]:
    if columns is not None:
        return {k: ex[k] for k in columns}
    if consume_id:
        return {k: v for k, v in ex.items() if k != "id"}
    return dict(ex)


def _iter_dataset(
    dataset: Iterable[Mapping[str, Any]],
    ids: _IdsStrategy,
    columns: list[str] | None,
    consume_id: bool,
    limit: int | None,
    prefix: str,
    shard: tuple[int, int] | None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """(id, row) for each example as `dataset` yields it, keeping only shard `shard`'s rows."""
    bounded: Iterable[Mapping[str, Any]] = (
        itertools.islice(dataset, min(max(0, limit), sys.maxsize)) if limit is not None else dataset
    )
    for i, ex in enumerate(bounded):
        row = _extract_row(ex, columns, consume_id)
        rid = _row_id(ids, ex, row, i, prefix)
        if shard is not None and shard_of(rid, shard[1]) != shard[0]:
            continue
        yield rid, row


def _iter_decoding_late(
    dataset: Any,
    repo: str,
    token: str | None,
    ids: str | tuple[Literal["column"], str],
    columns: list[str] | None,
    consume_id: bool,
    limit: int | None,
    prefix: str,
    shard: tuple[int, int] | None,
    skip: AbstractSet[str] | None = None,
    on_skip: Callable[[str], None] | None = None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Like `_iter_dataset` for an IterableDataset loaded here from `repo`, with an index or
    column id: the id is known before the example is decoded, so examples are read undecoded
    and only this shard's unskipped rows are decoded (an image or audio decode is the cost)."""
    features = dataset.features
    token_per_repo_id: dict[str, str | bool | None] | None = {repo: token} if token is not None else None
    col = _column_id_name(ids)
    key_features = None
    if col is not None and col in features and _has_decodable_feature(features[col]):
        from datasets import Features

        key_features = Features({col: features[col]})
    raw_iter = dataset.decode(False)
    bounded = itertools.islice(raw_iter, min(max(0, limit), sys.maxsize)) if limit is not None else raw_iter
    for i, ex in enumerate(bounded):
        if key_features is not None and col is not None:
            key_ex = key_features.decode_example({col: ex[col]}, token_per_repo_id=token_per_repo_id)
            rid = _row_id(ids, key_ex, None, i, prefix)
        else:
            rid = _row_id(ids, ex, None, i, prefix)
        if shard is not None and shard_of(rid, shard[1]) != shard[0]:
            continue
        if skip is not None and rid in skip:
            if on_skip is not None:
                on_skip(rid)
            continue
        ex = features.decode_example(ex, token_per_repo_id=token_per_repo_id)
        yield rid, _extract_row(ex, columns, consume_id)


def _parquet_column_id(ids: Any) -> str | None:
    if callable(ids) or ids in ("index", "content"):
        return None
    if isinstance(ids, tuple):
        return _column_id_name(ids)
    raise ValueError(
        f"parquet_rows ids must be 'index', 'content', ('column', name), or a callable, got {ids!r}"
    )


def _has_hidden_segment(path: str, base_prefix: str) -> bool:
    """True if any path segment below `base_prefix` starts with `.` or `__saturate`."""
    rel = path[len(base_prefix) :] if base_prefix and path.startswith(base_prefix) else path
    return any(seg.startswith((".", "__saturate")) for seg in rel.lstrip("/").split("/") if seg)


def _strict_glob_detail(fs: Any, pattern: str) -> dict[str, dict[str, Any]]:
    """Strict glob with `detail=True` that propagates listing errors at EVERY traversal depth.

    fsspec's default `AbstractFileSystem.walk()` drops `on_error='raise'` when recursing into
    subdirectories, silently omitting unreadable subtrees. For filesystems inheriting that
    default `glob`/`find`/`walk` implementation, walk directories directly via `fs.ls()` so any
    nested `PermissionError` or operational `OSError` raises loudly (a missing top-level root
    still returns `{}` matching glob semantics)."""
    import re

    import fsspec
    from fsspec.utils import glob_translate

    afs = fsspec.AbstractFileSystem
    if (
        isinstance(fs, afs)
        and type(fs).glob is afs.glob
        and type(fs).find is afs.find
        and type(fs).walk is afs.walk
    ):
        ends_with_sep = pattern.endswith("/") or (os.sep != "/" and pattern.endswith(os.sep))
        stripped = fs._strip_protocol(pattern)
        append_slash = ends_with_sep or stripped.endswith("/**") or stripped == "**"
        magic = [stripped.find(ch) for ch in "*?[" if ch in stripped]
        if not magic:
            if fs.exists(stripped):
                return {stripped: fs.info(stripped)}
            return {}
        min_idx = min(magic)
        if "/" in stripped[:min_idx]:
            cut = stripped[:min_idx].rindex("/")
            root = stripped[: cut + 1]
            tail = stripped[cut + 1 :]
        else:
            root = ""
            tail = stripped
        maxdepth = None if "**" in stripped else tail.count("/") + 1
        allpaths: dict[str, dict[str, Any]] = {}
        stack: list[tuple[str, int]] = [(root, 1)]
        while stack:
            cur, depth = stack.pop()
            try:
                entries = fs.ls(cur, detail=True)
            except FileNotFoundError:
                if depth == 1:
                    return {}
                continue
            for info in entries:
                name = info["name"].rstrip("/")
                allpaths[name] = info
                if info.get("type") == "directory" and name != cur.rstrip("/"):
                    if maxdepth is None or depth < maxdepth:
                        stack.append((name, depth + 1))
        regex = re.compile(glob_translate(stripped + ("/" if ends_with_sep else "")))
        return {
            p: info
            for p, info in sorted(allpaths.items())
            if regex.match(p + "/" if append_slash and info.get("type") == "directory" else p)
        }

    try:
        return fs.glob(pattern, detail=True, on_error="raise")
    except TypeError as e:
        if "on_error" not in str(e) and "unexpected keyword" not in str(e):
            raise
        return fs.glob(pattern, detail=True)


def _parquet_schema_matches(first: pa.Schema, other: pa.Schema) -> bool:
    if not first.equals(other, check_metadata=False):
        return False
    return (first.metadata or {}).get(b"huggingface") == (other.metadata or {}).get(b"huggingface")


def parquet_rows(
    path: str | Path,
    *,
    columns: list[str] | None = None,
    ids: Literal["index", "content"]
    | tuple[Literal["column"], str]
    | Callable[[dict[str, Any]], object] = "index",
    limit: int | None = None,
    shard: tuple[int, int] | None = None,
    batch_size: int = 1024,
) -> Rows:
    """Stream `(id, row)` pairs from a local or remote Parquet file, directory, or glob with
    zero `datasets` dependency and full Arrow schema discovery from the first file's footer."""
    if shard is not None:
        shard = check_shard(shard)
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"parquet_rows() requires batch_size >= 1, got {batch_size!r}")
    column_id = _parquet_column_id(ids)
    consume_id = column_id == "id"
    payload_columns = (
        list(dict.fromkeys(c for c in columns if not (consume_id and c == "id")))
        if columns is not None
        else None
    )
    if ids == "content" and payload_columns == []:
        raise ValueError(
            "parquet_rows(): ids='content' cannot be used with columns=[] "
            "(every row would collide on content_id({})); select at least one column or use ids='index'"
        )

    import fsspec
    import pyarrow.parquet as pq

    from saturate._store import _is_local_fs, _open_part_read

    raw_path = os.fspath(path)
    fs, root = fsspec.core.url_to_fs(raw_path)
    is_local = _is_local_fs(fs)

    # Check literal directory / file existence BEFORE glob metacharacters so valid paths with
    # brackets (e.g. `data[1]/part.parquet` or parametrized pytest tmp_path) are not glob-mangled.
    if raw_path.endswith("/") or fs.isdir(root):
        base_prefix = root.rstrip("/")
        try:
            entries = fs.ls(base_prefix, detail=True)
        except FileNotFoundError:
            if is_local:
                raise FileNotFoundError(f"parquet_rows(): file not found: {raw_path!r}") from None
            entries = []
        files = sorted(
            info["name"]
            for info in entries
            if info.get("type") != "directory"
            and info["name"].endswith(".parquet")
            and not _has_hidden_segment(info["name"], base_prefix)
        )
    elif fs.exists(root):
        files = [root]
    elif any(ch in root for ch in "*?["):
        magic_idx = min(root.index(ch) for ch in "*?[" if ch in root)
        base_prefix = root[:magic_idx].rsplit("/", 1)[0] if "/" in root[:magic_idx] else ""
        try:
            infos = _strict_glob_detail(fs, root)
        except FileNotFoundError:
            infos = {}
        files = sorted(
            p
            for p, info in infos.items()
            if info.get("type") != "directory" and not _has_hidden_segment(p, base_prefix)
        )
    else:
        raise FileNotFoundError(f"parquet_rows(): file not found: {raw_path!r}")

    if not files:
        return Rows(lambda _s, _sk, _on: iter(()), arrow_schema=None, shard=shard)

    with _open_part_read(fs, files[0], local=is_local) as f:
        file_schema = pq.ParquetFile(f, pre_buffer=False).schema_arrow

    needed = set(columns or ()) | ({column_id} if column_id is not None else set())
    missing = sorted(needed - set(file_schema.names))
    if missing:
        raise ValueError(
            f"parquet_rows(): column(s) {missing} not found in {files[0]!r} "
            f"(available: {list(file_schema.names)})"
        )

    payload_schema = _restrict_payload_schema(file_schema, payload_columns, consume_id)
    assert payload_schema is not None
    out_cols = list(payload_schema.names)
    if callable(ids) or columns is None:
        read_cols: list[str] | None = None
    else:
        read_cols = list(dict.fromkeys([*out_cols, *([column_id] if column_id is not None else [])]))

    def _factory(
        eff_shard: tuple[int, int] | None,
        _skip: AbstractSet[str] | None,
        _on_skip: Callable[[str], None] | None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        max_rows = max(0, limit) if limit is not None else None
        if max_rows == 0:
            return
        global_idx = 0
        for file_idx, file_path in enumerate(files):
            with _open_part_read(fs, file_path, local=is_local) as f:
                pf = pq.ParquetFile(f, pre_buffer=False)
                if file_idx > 0:
                    other_schema = pf.schema_arrow
                    missing_other = sorted(needed - set(other_schema.names))
                    if missing_other:
                        raise ValueError(
                            f"parquet_rows(): {file_path!r} is missing column(s) {missing_other} "
                            f"present in {files[0]!r}"
                        )
                    other_payload = _restrict_payload_schema(other_schema, payload_columns, consume_id)
                    if other_payload is None or not _parquet_schema_matches(payload_schema, other_payload):
                        raise ValueError(
                            f"parquet_rows(): schema or Hugging Face metadata of {file_path!r} "
                            f"does not match {files[0]!r}"
                        )
                if read_cols == []:
                    # Zero columns needed (columns=[] with non-column ids): use footer row count
                    # directly without reading or converting any physical column data.
                    n_rows = pf.metadata.num_rows
                    if max_rows is not None:
                        n_rows = min(n_rows, max_rows - global_idx)
                    for _ in range(n_rows):
                        row: dict[str, Any] = {}
                        rid = _row_id(ids, row, row, global_idx, "row")
                        global_idx += 1
                        if eff_shard is None or shard_of(rid, eff_shard[1]) == eff_shard[0]:
                            yield rid, row
                    if max_rows is not None and global_idx >= max_rows:
                        return
                    continue
                remaining = None if max_rows is None else max_rows - global_idx
                cur_batch = batch_size if remaining is None else min(batch_size, remaining)
                for batch in pf.iter_batches(batch_size=cur_batch, columns=read_cols):
                    if max_rows is not None:
                        rem = max_rows - global_idx
                        if rem <= 0:
                            return
                        if batch.num_rows > rem:
                            batch = batch.slice(0, rem)
                    for ex in batch.to_pylist(maps_as_pydicts="strict"):
                        row = ex if (columns is None and not consume_id) else {k: ex[k] for k in out_cols}
                        rid = _row_id(ids, ex, row, global_idx, "row")
                        global_idx += 1
                        if eff_shard is None or shard_of(rid, eff_shard[1]) == eff_shard[0]:
                            yield rid, row
                        if max_rows is not None and global_idx >= max_rows:
                            return

    return Rows(_factory, arrow_schema=payload_schema, shard=shard)


def _bucket_arrow_schema(read: bool) -> pa.Schema:
    import pyarrow as pa

    fields = [("path", pa.string()), ("bytes", pa.binary())] if read else [("path", pa.string())]
    return pa.schema(fields)


def _local_rel_under_root(
    path: str,
    real_root: str,
    abs_root: str,
    *,
    pathmod: Any = os.path,
) -> str:
    """Validate that local `path` resolves under `real_root` (blocking `..` and symlink escapes,
    cross-platform including Windows drives) and return a forward-slash root-relative ID that
    preserves distinct in-root symlink paths."""
    real_path = pathmod.realpath(path)
    try:
        real_under = pathmod.commonpath([real_root, real_path]) == real_root
    except ValueError:
        real_under = False
    if not real_under:
        raise ValueError(f"{path!r} is not under root {real_root!r}")
    abs_path = pathmod.abspath(path)
    try:
        lex_under = pathmod.commonpath([abs_root, abs_path]) == abs_root
    except ValueError:
        lex_under = False
    rel_os = pathmod.relpath(abs_path, abs_root) if lex_under else pathmod.relpath(real_path, real_root)
    return rel_os.replace(pathmod.sep, "/")


def bucket_rows(
    pattern: str,
    *,
    ids: Literal["path"] | Callable[[str], object] = "path",
    root: str | None = None,
    skip: AbstractSet[str] | None = None,
    limit: int | None = None,
    read: bool = True,
    prefetch: int = 8,
    shard: tuple[int, int] | None = None,
) -> Rows:
    """Objects matching an fsspec glob -> (id, {"path", "bytes"}) — the raw-object
    input shape (an input dir of images, scans, PDFs...). Works on any fsspec
    URI: hf://buckets/org/name/scans/**/*.png, s3://..., or a local directory
    (which is what the tests use).

    Chosen over datasets/imagefolder deliberately: measured 1.6x faster on a
    real bucket, and streaming imagefolder drops the file path,
    leaving no stable id to hang resume on. Here the id IS the path ("path",
    default; or any callable path -> id): the path fsspec lists, without the
    scheme ("buckets/org/b/scans/vol1/p1.png" for
    "hf://buckets/org/b/scans/vol1/p1.png", "bucket/key" for s3, the absolute
    path for a local file). The id does not depend on the glob, so vol1/*.png
    and vol2/*.png never share an id, and widening a glob to **/*.png keeps
    every id it already had. Pass `root` (a URI or path that every match lies
    under) to drop that prefix from the ids (and pass the root-relative path
    to callable `ids`): shorter ids, or ids that survive moving a local
    directory. A match outside `root` raises.

    `skip` filters paths BEFORE any bytes are read — id-first resume for
    buckets: pass `existing_ids(output)` and a re-run pays listing only, not
    transfer (and `pump()` pushes down the sink's resume skip-set and `shard=`
    automatically). `shard=(rank, world)` keeps only the paths whose id belongs
    to that shard (`shard_of`, CONTRACT §2), also before any read: each shard
    lists the whole glob and fetches only its own objects. `limit` keeps the
    first `limit` objects of the sorted listing, before shard and skip, as
    `limit` in dataset_rows does: K shards with one limit cover those objects
    between them, and a re-run with the same limit finishes the same objects
    rather than taking new ones. `read=False` yields {"path"} rows
    without fetching (manifest / counting passes). `prefetch` reads ahead with
    a BOUNDED window of that many in-flight fetches — sequential remote reads
    would starve a fast consumer, and an unbounded prefetch would hold a
    bucket's worth of bytes in RAM.

    No decode, no transforms (PDF-to-pages etc. stay a caller concern —
    decode explodes one object into N rows, which silently changes id
    semantics; see docs/decisions.md).
    """
    import fsspec

    if not callable(ids) and ids != "path":
        raise ValueError(
            f'bucket_rows ids must be "path" or a callable, got {ids!r} — '
            "silently falling back to path ids would violate the caller's resume scheme"
        )
    if shard is not None:
        shard = check_shard(shard)

    # url_to_fs resolves the scheme (and chained URIs like zip://...::archive.zip)
    # and returns the filesystem-native path — glob and id derivation both use IT,
    # never a re-parse of the original URI. Globbing, IO and URI chaining are all
    # fsspec/HfFileSystem's.
    fs, glob_path = fsspec.core.url_to_fs(pattern)
    if pattern.split("::", 1)[0].endswith("/") and not glob_path.endswith("/"):
        glob_path += "/"
    proto = fs.protocol if isinstance(fs.protocol, tuple) else (fs.protocol,)
    is_local_fs = "file" in proto
    base_path = ""
    real_root = ""
    abs_root = ""
    if root is not None:
        root_fs, root_path = fsspec.core.url_to_fs(root)
        if type(root_fs) is not type(fs) or root_fs != fs:
            raise ValueError(
                f"root {root!r} is not on the same filesystem as {pattern!r}: "
                "give it with the same scheme (e.g. hf://buckets/org/name/scans)"
            )
        if is_local_fs:
            real_root = os.path.realpath(root_path)
            abs_root = os.path.abspath(root_path)
        else:
            cleaned = root_path.rstrip("/")
            base_path = f"{cleaned}/" if cleaned else ("/" if root_path.startswith("/") else "")
    try:
        infos = _strict_glob_detail(fs, glob_path)
    except FileNotFoundError:
        infos = {}
    paths = sorted(p for p, i in infos.items() if i.get("type") != "directory")

    def _schema_fn() -> pa.Schema:
        return _bucket_arrow_schema(read)

    if not paths:
        return Rows(lambda _s, _sk, _on: iter(()), arrow_schema=_schema_fn, shard=shard)

    def rid_of(path: str) -> str:
        if root is not None:
            if is_local_fs:
                rel = _local_rel_under_root(path, real_root, abs_root)
            else:
                if base_path and not path.startswith(base_path):
                    raise ValueError(f"{path!r} is not under root {base_path!r}")
                rel = path[len(base_path) :] if base_path else path
        else:
            rel = path
        if callable(ids):
            raw = ids(rel)
            if raw is None:
                raise ValueError(
                    f"id strategy produced no id ({raw!r}) for {path!r} — refusing to "
                    'collide rows on "None"/""; fix the callable or use ids="path"'
                )
            rid = str(raw)  # once: a stateful __str__ cannot pass the check and then emit another id
            if rid == "":
                raise ValueError(
                    f"id strategy produced no id ({rid!r}) for {path!r} — refusing to "
                    'collide rows on "None"/""; fix the callable or use ids="path"'
                )
        else:
            rid = rel
        try:
            rid.encode("utf-8")
        except UnicodeEncodeError as e:
            raise ValueError(
                f"id strategy produced invalid UTF-8 id ({rid!r}) for {path!r} — "
                "every row needs a valid UTF-8 id (CONTRACT §2)"
            ) from e
        return rid

    if limit is not None:
        paths = paths[: max(0, limit)]  # the first `limit` objects, before shard and skip
    items: list[tuple[str, str]] = []
    for p in paths:
        rid = rid_of(p)
        if not rid:
            raise ValueError(f"id strategy produced no id for {p!r}")
        items.append((rid, p))

    def _factory(
        eff_shard: tuple[int, int] | None,
        pushed_skip: AbstractSet[str] | None,
        on_skip: Callable[[str], None] | None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        selected: list[tuple[str, str]] = []
        for rid, p in items:
            if eff_shard is not None and shard_of(rid, eff_shard[1]) != eff_shard[0]:
                continue
            if skip is not None and rid in skip:
                continue
            if pushed_skip is not None and rid in pushed_skip:
                if on_skip is not None:
                    on_skip(rid)
                continue
            selected.append((rid, p))
        if not selected:
            return
        yield from (_fetch(fs, selected, prefetch) if read else _listed(selected))

    return Rows(_factory, arrow_schema=_schema_fn, shard=shard)


def _listed(selected: list[tuple[str, str]]) -> Iterator[tuple[str, dict]]:
    for rid, p in selected:
        yield rid, {"path": p}


def _fetch(fs, selected: list[tuple[str, str]], prefetch: int) -> Iterator[tuple[str, dict]]:
    from concurrent.futures import ThreadPoolExecutor

    def fetch(item):
        rid, p = item
        with fs.open(p, "rb") as f:
            return rid, {"path": p, "bytes": f.read()}

    window = max(1, prefetch)
    with ThreadPoolExecutor(max_workers=window) as pool:
        yield from rolling_map(selected, fetch, pool, window)  # never > window bytes-in-flight
