"""Independent Python + PyArrow differential oracle for ParquetSink.

This module never asks production `sink.probe()` or `saturate.schema` helpers for an expected
verdict. Schemas and rows are generated from an explicit specification whose valid values and
single-violation neighbors are known by construction; PyArrow's own readers/writers provide the
independent storage checks. Compatible with PyArrow >= 21 (lowest-core) and 26.
"""

from __future__ import annotations

import collections
import copy
import dataclasses
import datetime as dt
import importlib.util
import json
import os
import random
import tempfile
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from saturate import ParquetSink, read_errors, read_output
from saturate.sink import ERRORS_DIR, error_row


def _pyarrow_major_minor() -> tuple[int, int]:
    import re

    m = re.match(r"^(\d+)\.(\d+)(?:\.(\d+))?(.*)$", (pa.__version__ or "").strip())
    if not m:
        return (0, 0)
    major, minor = int(m.group(1)), int(m.group(2))
    patch = int(m.group(3)) if m.group(3) is not None else 0
    suffix = m.group(4)
    if suffix and not re.match(r"^(?:\.post\d+)?(?:\+.*)?$", suffix):
        if patch > 0:
            return (major, minor)
        if minor > 0:
            return (major, minor - 1)
        return (major - 1, 999) if major > 0 else (0, 0)
    return (major, minor)


PA_VER = _pyarrow_major_minor()
DEEP = os.environ.get("SATURATE_DEEP", "") != ""
MAX_EXAMPLES = 200 if DEEP else 25
_SETTINGS = settings(
    max_examples=MAX_EXAMPLES,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

_SCALAR_TYPES: dict[str, pa.DataType] = {
    "int64": pa.int64(),
    "float64": pa.float64(),
    "string": pa.string(),
    "large_string": pa.large_string(),
    "binary": pa.binary(),
    "bool": pa.bool_(),
    "date32": pa.date32(),
    "timestamp": pa.timestamp("us", tz="UTC"),
}
_SCALAR_KINDS = tuple(_SCALAR_TYPES)
_DICT_KINDS = ("string", "binary")
_SCALAR_EDGE_VALUES: dict[str, tuple[Any, ...]] = {
    "int64": (0, -1, 1, 2**31, -(2**31)),
    "float64": (0.0, -1.5, 2.25, 1e6),
    "string": ("", "hello", "héllo🚀", "z"),
    "large_string": ("", "large-✓", "alpha", "omega"),
    "binary": (b"", b"blob\x00\xff", b"abc", b"\x01\x02"),
    "bool": (False, True),
    "date32": (dt.date(1970, 1, 1), dt.date(2024, 2, 29), dt.date(1900, 1, 1)),
    "timestamp": (
        dt.datetime(1970, 1, 1, tzinfo=dt.UTC),
        dt.datetime(2024, 2, 29, 12, 34, 56, 123456, tzinfo=dt.UTC),
        dt.datetime(2000, 1, 1, tzinfo=dt.UTC),
    ),
}
_KEY_POOLS: dict[str, tuple[Any, ...]] = {
    "int64": (-2, 0, 3, 9),
    "float64": (-1.5, 0.0, 2.5, 8.0),
    "string": ("a", "b", "c", "d"),
    "large_string": ("a", "b", "c", "d"),
    "binary": (b"a", b"b", b"c", b"d"),
    "bool": (False, True),
    "date32": (dt.date(2020, 1, 1), dt.date(2021, 1, 1), dt.date(2022, 1, 1)),
    "timestamp": (
        dt.datetime(2020, 1, 1, tzinfo=dt.UTC),
        dt.datetime(2021, 1, 1, tzinfo=dt.UTC),
        dt.datetime(2022, 1, 1, tzinfo=dt.UTC),
    ),
}


# ---------------------------------------------------------------------------
# Schema specification (independent of saturate.schema)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ScalarSpec:
    kind: str
    dictionary: bool = False


@dataclasses.dataclass(frozen=True)
class StructSpec:
    fields: tuple[FieldSpec, ...]


@dataclasses.dataclass(frozen=True)
class ListSpec:
    item: FieldSpec
    large: bool = False


@dataclasses.dataclass(frozen=True)
class FixedListSpec:
    item: FieldSpec
    size: int = 2


@dataclasses.dataclass(frozen=True)
class MapSpec:
    key: ScalarSpec
    item: FieldSpec
    keys_sorted: bool = False


Spec = ScalarSpec | StructSpec | ListSpec | FixedListSpec | MapSpec


@dataclasses.dataclass(frozen=True)
class FieldSpec:
    nullable: bool
    spec: Spec


@dataclasses.dataclass(frozen=True)
class Node:
    name: str
    nullable: bool
    spec: Spec
    dtype: pa.DataType
    children: tuple[Node, ...] = ()


def _arrow_field(node: Node) -> pa.Field:
    return pa.field(node.name, node.dtype, nullable=node.nullable)


def _field_node(name: str, field: FieldSpec) -> Node:
    # Parquet cannot read a non-nullable FixedSizeList inside a nullable container on PyArrow
    # < 26; keeping the wrapper nullable is always safe and still exercises FSL values.
    nullable = True if isinstance(field.spec, FixedListSpec) else field.nullable
    return _node_from_spec(name, nullable, field.spec)


def _node_from_spec(name: str, nullable: bool, spec: Spec) -> Node:
    if isinstance(spec, ScalarSpec):
        base = _SCALAR_TYPES[spec.kind]
        dtype = pa.dictionary(pa.int32(), base) if spec.dictionary else base
        return Node(name, nullable, spec, dtype)
    if isinstance(spec, StructSpec):
        children = tuple(_field_node(f"f{i}", field) for i, field in enumerate(spec.fields))
        return Node(name, nullable, spec, pa.struct([_arrow_field(child) for child in children]), children)
    if isinstance(spec, ListSpec):
        item = _field_node("item", spec.item)
        dtype = pa.large_list(_arrow_field(item)) if spec.large else pa.list_(_arrow_field(item))
        return Node(name, nullable, spec, dtype, (item,))
    if isinstance(spec, FixedListSpec):
        item = _field_node("item", spec.item)
        return Node(name, nullable, spec, pa.list_(_arrow_field(item), spec.size), (item,))
    if isinstance(spec, MapSpec):
        key = _node_from_spec("k", False, spec.key)
        item = _field_node("v", spec.item)
        dtype = pa.map_(_arrow_field(key), _arrow_field(item), keys_sorted=spec.keys_sorted)
        return Node(name, nullable, spec, dtype, (key, item))
    raise TypeError(f"unknown schema spec: {spec!r}")


def _build_declared_nodes(fields: tuple[FieldSpec, ...]) -> tuple[Node, ...]:
    return tuple(_field_node(f"f{i}", field) for i, field in enumerate(fields))


def _declared_schema(nodes: tuple[Node, ...]) -> pa.Schema:
    return pa.schema([pa.field("id", pa.string(), nullable=False), *(_arrow_field(node) for node in nodes)])


def _scalar_spec_strategy(*, dictionary: bool | None = None) -> st.SearchStrategy[ScalarSpec]:
    plain = st.builds(ScalarSpec, kind=st.sampled_from(_SCALAR_KINDS), dictionary=st.just(False))
    if dictionary is False:
        return plain
    wrapped = st.builds(ScalarSpec, kind=st.sampled_from(_DICT_KINDS), dictionary=st.just(True))
    if dictionary is True:
        return wrapped
    return st.one_of(plain, wrapped)


def _spec_strategy(depth: int) -> st.SearchStrategy[Spec]:
    scalar = _scalar_spec_strategy()
    if depth <= 0:
        return scalar
    child = _spec_strategy(depth - 1)
    field = st.builds(FieldSpec, nullable=st.booleans(), spec=child)
    struct_spec = st.builds(
        StructSpec,
        fields=st.lists(field, min_size=1, max_size=3).map(tuple),
    )
    list_spec = st.builds(ListSpec, item=field, large=st.booleans())
    map_spec = st.builds(
        MapSpec,
        key=_scalar_spec_strategy(dictionary=False),
        item=field,
        keys_sorted=st.booleans(),
    )
    choices: list[st.SearchStrategy[Spec]] = [scalar, struct_spec, list_spec, map_spec]
    if PA_VER >= (26, 0):
        choices.append(st.builds(FixedListSpec, item=field, size=st.integers(min_value=1, max_value=2)))
    return st.one_of(*choices)


def _concat_fields(primitives: list[FieldSpec], extras: list[FieldSpec]) -> tuple[FieldSpec, ...]:
    return tuple(primitives) + tuple(extras)


_PRIMITIVE_FIELD = st.builds(FieldSpec, nullable=st.booleans(), spec=_scalar_spec_strategy())
_ARBITRARY_FIELD = st.builds(FieldSpec, nullable=st.booleans(), spec=_spec_strategy(2))
_SCHEMA_FIELDS = st.builds(
    _concat_fields,
    primitives=st.lists(_PRIMITIVE_FIELD, min_size=2, max_size=3),
    extras=st.lists(_ARBITRARY_FIELD, min_size=0, max_size=2),
)


# ---------------------------------------------------------------------------
# Value generation and single-violation neighbors
# ---------------------------------------------------------------------------


def _is_null(node: Node, variant: int) -> bool:
    return node.nullable and variant > 0 and variant % 3 == 2


def _gen_value(node: Node, variant: int, *, force_present: bool = False) -> Any:
    if not force_present and _is_null(node, variant):
        return None
    spec = node.spec
    if isinstance(spec, ScalarSpec):
        pool = _SCALAR_EDGE_VALUES[spec.kind]
        return pool[variant % len(pool)]
    if isinstance(spec, StructSpec):
        return {
            child.name: _gen_value(child, variant + i, force_present=force_present)
            for i, child in enumerate(node.children)
        }
    if isinstance(spec, FixedListSpec):
        item_node = node.children[0]
        return [_gen_value(item_node, variant + i + 1, force_present=force_present) for i in range(spec.size)]
    if isinstance(spec, ListSpec):
        item_node = node.children[0]
        n = 1 if force_present else (0 if variant % 5 == 1 else 1 + (variant % 3))
        return [_gen_value(item_node, variant + i + 1, force_present=force_present) for i in range(n)]
    if isinstance(spec, MapSpec):
        key_node, item_node = node.children
        if not force_present and variant % 5 == 1:
            return []
        assert isinstance(key_node.spec, ScalarSpec)
        pool = _KEY_POOLS[key_node.spec.kind]
        n = 1 if force_present else min(1 + (variant % 3), len(pool))
        entries = [
            (
                pool[i],
                _gen_value(item_node, variant + i + 1, force_present=force_present),
            )
            for i in range(n)
        ]
        if spec.keys_sorted:
            entries.sort(key=lambda pair: pair[0])
        elif variant % 2 == 0 and len(entries) > 1:
            entries.reverse()
        return entries
    raise TypeError(f"unknown node spec: {spec!r}")


def _set_at(
    value: Any,
    node: Node,
    steps: tuple[str, ...],
    mutator: Any,
) -> Any:
    if not steps:
        return mutator(node, value)
    step, rest = steps[0], steps[1:]
    spec = node.spec
    if isinstance(spec, StructSpec):
        child = next(c for c in node.children if c.name == step)
        value[step] = _set_at(value[step], child, rest, mutator)
        return value
    if isinstance(spec, (ListSpec, FixedListSpec)):
        child = node.children[0]
        value[0] = _set_at(value[0], child, rest, mutator)
        return value
    if isinstance(spec, MapSpec):
        key_node, item_node = node.children
        key, item = value[0]
        if step == "map_k":
            key = _set_at(key, key_node, rest, mutator)
        elif step == "map_v":
            item = _set_at(item, item_node, rest, mutator)
        else:
            raise AssertionError(f"bad map step {step!r}")
        value[0] = (key, item)
        return value
    raise AssertionError(f"cannot descend into {node.dtype} with step {step!r}")


def _walk(node: Node, steps: tuple[str, ...], path: str) -> list[tuple[Node, tuple[str, ...], str]]:
    found = [(node, steps, path)]
    spec = node.spec
    if isinstance(spec, StructSpec):
        for child in node.children:
            found.extend(_walk(child, steps + (child.name,), f"{path}.{child.name}"))
    elif isinstance(spec, (ListSpec, FixedListSpec)):
        found.extend(_walk(node.children[0], steps + ("[]",), f"{path}[]"))
    elif isinstance(spec, MapSpec):
        key_node, item_node = node.children
        found.extend(_walk(key_node, steps + ("map_k",), f"{path}[].k"))
        found.extend(_walk(item_node, steps + ("map_v",), f"{path}[].v"))
    return found


def _mutated_payload(
    base_payload: dict[str, Any],
    nodes: tuple[Node, ...],
    steps: tuple[str, ...],
    mutator: Any,
) -> dict[str, Any]:
    payload = copy.deepcopy(base_payload)
    top = steps[0]
    node = next(n for n in nodes if n.name == top)
    payload[top] = _set_at(payload[top], node, steps[1:], mutator)
    return payload


def _pick_spread(
    targets: list[tuple[Node, tuple[str, ...], str]], limit: int
) -> list[tuple[Node, tuple[str, ...], str]]:
    if len(targets) <= limit:
        return targets
    chosen: list[tuple[Node, tuple[str, ...], str]] = []
    top = [target for target in targets if len(target[1]) == 1]
    nested = [target for target in targets if len(target[1]) > 1]
    if top:
        chosen.append(top[0])
    if nested:
        chosen.append(nested[0])
    for target in targets:
        if len(chosen) >= limit:
            break
        if target not in chosen:
            chosen.append(target)
    return chosen[:limit]


def _declared_violations(
    nodes: tuple[Node, ...], base_payload: dict[str, Any]
) -> list[tuple[str, dict[str, Any], str]]:
    targets: list[tuple[Node, tuple[str, ...], str]] = []
    for node in nodes:
        targets.extend(_walk(node, (node.name,), node.name))
    violations: list[tuple[str, dict[str, Any], str]] = []

    top_extra = copy.deepcopy(base_payload)
    top_extra["undeclared_top"] = 1
    violations.append(("undeclared-top", top_extra, "undeclared top-level key"))

    struct_targets = [target for target in targets if isinstance(target[0].spec, StructSpec)]
    for i, (_node, steps, path) in enumerate(_pick_spread(struct_targets, 4)):
        payload = _mutated_payload(
            base_payload,
            nodes,
            steps,
            lambda _n, value: {**value, "undeclared_field": 1},
        )
        violations.append((f"undeclared-struct-{i}", payload, f"undeclared nested struct key at {path}"))

    nonnull_targets = [target for target in targets if not target[0].nullable]
    for i, (_node, steps, path) in enumerate(_pick_spread(nonnull_targets, 4)):
        payload = _mutated_payload(base_payload, nodes, steps, lambda _n, _v: None)
        violations.append((f"null-nonnull-{i}", payload, f"null in non-nullable field {path}"))

    int_targets = [
        target
        for target in targets
        if isinstance(target[0].spec, ScalarSpec)
        and target[0].spec.kind == "int64"
        and not target[0].spec.dictionary
    ]
    if int_targets:
        _node, steps, path = int_targets[0]
        payload = _mutated_payload(base_payload, nodes, steps, lambda _n, _v: "not-an-int")
        violations.append(("wrong-type-int", payload, f"string in int64 field {path}"))

    text_targets = [
        target
        for target in targets
        if isinstance(target[0].spec, ScalarSpec)
        and target[0].spec.kind in ("string", "large_string")
        and not target[0].spec.dictionary
    ]
    if text_targets:
        _node, steps, path = text_targets[0]
        # Non-UTF-8 bytes are unambiguously not a string value (Arrow rejects valid UTF-8
        # bytes by decoding them, which would not be a single-violation neighbor).
        payload = _mutated_payload(base_payload, nodes, steps, lambda _n, _v: b"\xff\xfe")
        violations.append(("wrong-type-string", payload, f"binary blob in string field {path}"))

    return violations


def _assert_exact_value(expected: Any, actual: Any, path: str) -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path}: expected dict, got {type(actual).__name__}"
        assert set(actual) == set(expected), f"{path}: keys {set(actual)} != {set(expected)}"
        for key, value in expected.items():
            _assert_exact_value(value, actual[key], f"{path}.{key}")
        return
    if isinstance(expected, list):
        assert isinstance(actual, list), f"{path}: expected list, got {type(actual).__name__}"
        assert len(actual) == len(expected), f"{path}: length {len(actual)} != {len(expected)}"
        for i, (exp_item, act_item) in enumerate(zip(expected, actual, strict=True)):
            _assert_exact_value(exp_item, act_item, f"{path}[{i}]")
        return
    assert actual == expected, f"{path}: expected {expected!r}, got {actual!r}"


def _assert_type_matches(expected: pa.DataType, actual: pa.DataType, path: str) -> None:
    if pa.types.is_dictionary(expected):
        assert pa.types.is_dictionary(actual), f"{path}: expected dictionary, got {actual}"
        assert expected.index_type == actual.index_type, f"{path}: index type differs"
        assert expected.ordered == actual.ordered, f"{path}: dictionary ordered flag differs"
        _assert_type_matches(expected.value_type, actual.value_type, f"{path}.value")
        return
    if pa.types.is_struct(expected):
        assert pa.types.is_struct(actual), f"{path}: expected struct, got {actual}"
        assert len(expected) == len(actual), f"{path}: struct field count differs"
        for exp_field, act_field in zip(expected, actual, strict=True):
            assert exp_field.name == act_field.name, f"{path}: field name {exp_field.name!r} differs"
            assert exp_field.nullable == act_field.nullable, (
                f"{path}.{exp_field.name}: nullability {exp_field.nullable} != {act_field.nullable}"
            )
            _assert_type_matches(exp_field.type, act_field.type, f"{path}.{exp_field.name}")
        return
    if pa.types.is_map(expected):
        assert pa.types.is_map(actual), f"{path}: expected map, got {actual}"
        assert expected.key_field.nullable == actual.key_field.nullable, f"{path}: map key nullability"
        assert expected.item_field.nullable == actual.item_field.nullable, f"{path}: map item nullability"
        _assert_type_matches(expected.key_type, actual.key_type, f"{path}[].key")
        _assert_type_matches(expected.item_type, actual.item_type, f"{path}[].value")
        return
    if pa.types.is_fixed_size_list(expected):
        assert pa.types.is_fixed_size_list(actual), f"{path}: expected fixed_size_list, got {actual}"
        assert expected.list_size == actual.list_size, f"{path}: fixed list size differs"
        assert expected.value_field.nullable == actual.value_field.nullable, f"{path}: item nullability"
        _assert_type_matches(expected.value_type, actual.value_type, f"{path}[]")
        return
    if pa.types.is_large_list(expected) or pa.types.is_large_list(actual):
        assert pa.types.is_large_list(expected) and pa.types.is_large_list(actual), (
            f"{path}: large_list mismatch {expected} vs {actual}"
        )
        assert expected.value_field.nullable == actual.value_field.nullable, f"{path}: item nullability"
        _assert_type_matches(expected.value_type, actual.value_type, f"{path}[]")
        return
    if pa.types.is_list(expected):
        assert pa.types.is_list(actual), f"{path}: expected list, got {actual}"
        assert expected.value_field.nullable == actual.value_field.nullable, f"{path}: item nullability"
        _assert_type_matches(expected.value_type, actual.value_type, f"{path}[]")
        return
    assert expected == actual, f"{path}: scalar type {expected} != {actual}"


def _assert_schema_matches(declared: pa.Schema, actual: pa.Schema) -> None:
    assert actual.names == declared.names, f"schema names {actual.names} != {declared.names}"
    for declared_field, actual_field in zip(declared, actual, strict=True):
        assert declared_field.name == actual_field.name
        assert declared_field.nullable == actual_field.nullable, (
            f"{declared_field.name}: nullability {declared_field.nullable} != {actual_field.nullable}"
        )
        _assert_type_matches(declared_field.type, actual_field.type, declared_field.name)


def _assert_buffer_invariants(sink: ParquetSink) -> None:
    assert len(sink._buf_weights) == len(sink._buf)
    assert sum(sink._buf_weights) == sink._buf_bytes


def _assert_error_sidecar(out: str, expected_ids: set[str]) -> None:
    errors = dict(read_errors(out))
    assert set(errors) == expected_ids, (
        f"error sidecar ids {sorted(errors)} != expected {sorted(expected_ids)}"
    )
    assert all(isinstance(message, str) and message for message in errors.values())
    sidecar_files = sorted((Path(out) / ERRORS_DIR).glob("err-*.jsonl"))
    assert sidecar_files, "expected error sidecar files"
    sidecar_ids: list[str] = []
    for path in sidecar_files:
        for line in path.read_text(encoding="ascii").splitlines():
            record = json.loads(line)
            assert isinstance(record["id"], str) and isinstance(record["error"], str)
            sidecar_ids.append(record["id"])
    assert collections.Counter(sidecar_ids) == collections.Counter(expected_ids)


# ---------------------------------------------------------------------------
# Declared-mode differential property
# ---------------------------------------------------------------------------


@_SETTINGS
@given(
    fields=_SCHEMA_FIELDS,
    n_valid=st.integers(min_value=4, max_value=7),
    flush_every=st.sampled_from([2, 3, 5]),
    flush_bytes=st.sampled_from([None, 2048, 8192]),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_declared_schema_differential_oracle(
    fields: tuple[FieldSpec, ...],
    n_valid: int,
    flush_every: int,
    flush_bytes: int | None,
    seed: int,
) -> None:
    """Every conforming row is accepted and round-trips exactly; every single-violation neighbor
    is rejected by probe() and lands in the JSONL error sidecar."""
    nodes = _build_declared_nodes(fields)
    schema = _declared_schema(nodes)
    rng = random.Random(seed)
    expected_valid: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="arrow-oracle-declared-") as tmp:
        out = str(Path(tmp) / "out")
        base_payload = {node.name: _gen_value(node, 0, force_present=True) for node in nodes}
        # Let independent PyArrow round-trip the declared schema itself: Parquet normalizes some
        # wrappers differently on PyArrow 21 (e.g. large/list/dictionary inside map entries).
        expected_schema_path = Path(tmp) / "expected-schema.parquet"
        pq.write_table(
            pa.Table.from_pylist([{"id": "schema-sample", **base_payload}], schema=schema),
            expected_schema_path,
        )
        expected_schema = pq.read_schema(expected_schema_path)
        sink = ParquetSink(
            out,
            schema=schema,
            flush_every=flush_every,
            flush_bytes=flush_bytes,
            read_workers=1,
        )
        rows: list[tuple[str, str, dict[str, Any], str]] = []
        for i in range(n_valid):
            rid = f"ok-{i}"
            payload = {node.name: _gen_value(node, i + idx) for idx, node in enumerate(nodes)}
            expected_valid[rid] = payload
            rows.append(("valid", rid, payload, ""))
        rejected_ids: set[str] = set()
        for j, (tag, payload, reason) in enumerate(_declared_violations(nodes, base_payload)):
            rid = f"bad-{j}-{tag}"
            rejected_ids.add(rid)
            rows.append(("invalid", rid, payload, reason))
        rng.shuffle(rows)
        saw_nonempty_buffer = False
        for kind, rid, payload, reason in rows:
            record = {**payload, "id": rid, "error": None}
            if kind == "valid":
                try:
                    sink.probe(record)
                except (TypeError, ValueError, OverflowError) as exc:  # noqa: BLE001
                    pytest.fail(
                        f"declared schema falsely rejected known-valid row {rid}: {exc}; "
                        f"schema={schema}; payload={payload!r}"
                    )
                sink.append(record)
            else:
                try:
                    sink.probe(record)
                except (TypeError, ValueError, OverflowError) as exc:
                    sink.append(error_row(rid, exc))
                else:
                    pytest.fail(
                        f"declared schema accepted single-violation neighbor {rid} "
                        f"({reason}): schema={schema}; payload={payload!r}"
                    )
            _assert_buffer_invariants(sink)
            saw_nonempty_buffer = saw_nonempty_buffer or bool(sink._buf)
        sink.flush()
        _assert_buffer_invariants(sink)
        assert saw_nonempty_buffer, "declared-mode oracle never observed a non-empty buffer"

        out_rows = list(read_output(out))
        assert collections.Counter(rid for rid, _ in out_rows) == collections.Counter(
            {rid: 1 for rid in expected_valid}
        )
        got = dict(out_rows)
        assert set(got) == set(expected_valid), (
            f"false rejections {sorted(set(expected_valid) - set(got))}; "
            f"unexpected successes {sorted(set(got) - set(expected_valid))}"
        )
        for rid, expected_payload in expected_valid.items():
            _assert_exact_value(expected_payload, got[rid], rid)

        _assert_error_sidecar(out, rejected_ids)

        reader = ParquetSink(out, create=False, read_workers=1)
        assert reader.existing_ids(retry_errors=True) == set(expected_valid)
        assert reader.existing_ids(retry_errors=False) == set(expected_valid) | rejected_ids

        parts = sorted(Path(out).glob("part-*.parquet"))
        assert parts, "expected at least one success part"
        physical: collections.Counter[str] = collections.Counter()
        for part in parts:
            table = pq.read_table(part)
            _assert_schema_matches(expected_schema, table.schema)
            for row in table.to_pylist():
                physical[row["id"]] += 1
        expected_counts = collections.Counter({rid: 1 for rid in expected_valid})
        assert physical == expected_counts
        dir_table = pq.read_table(out)
        assert dir_table.num_rows == len(expected_valid)
        assert collections.Counter(dir_table["id"].to_pylist()) == expected_counts
        _assert_schema_matches(expected_schema, dir_table.schema)


# ---------------------------------------------------------------------------
# Dynamic-mode differential property
# ---------------------------------------------------------------------------

_MAP_TYPE = pa.map_(pa.string(), pa.int64())


def _map_scalar(pairs: list[tuple[str, int | None]]) -> Any:
    return pa.scalar(pairs, type=_MAP_TYPE)


def _scalar_payload_kind(value: Any) -> Any:
    if isinstance(value, pa.Scalar):
        return value.as_py()
    if isinstance(value, dict):
        return {key: _scalar_payload_kind(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_scalar_payload_kind(item) for item in value]
    return value


@dataclasses.dataclass(frozen=True)
class _DynamicPlan:
    seed: int
    n_initial: int
    n_later: int
    flush_every: int
    flush_bytes: int | None


_DYNAMIC_PLAN = st.builds(
    _DynamicPlan,
    seed=st.integers(min_value=0, max_value=2**31 - 1),
    n_initial=st.integers(min_value=1, max_value=3),
    n_later=st.integers(min_value=1, max_value=3),
    flush_every=st.sampled_from([2, 4, 64]),
    flush_bytes=st.sampled_from([None, 1_000_000]),
)

_CONFLICT_KINDS = (
    "blob-string",
    "label-binary",
    "count-float",
    "count-bool",
    "label-int",
    "meta-int-tag",
)


def _dynamic_base_payload(rng: random.Random, *, tag: str, variant: int) -> dict[str, Any]:
    label = "" if variant == 1 else f"label-{tag}-✓"
    blob = b"" if variant == 1 else bytes([variant % 251, 0, 255]) + f"blob-{tag}".encode()
    pairs: list[tuple[str, int | None]] = [(f"k{variant}", rng.randint(-50, 50))]
    if variant % 2 == 1:
        pairs.append((f"n{variant}", None))
    tags: list[str | None] = ["alpha"] if variant == 1 else [f"tag-{variant}", None]
    if variant % 3 == 0 and variant > 0:
        tags = []
    return {
        "count": rng.randint(-1000, 1000),
        "score": round(rng.uniform(-10.0, 10.0), 3),
        "label": label,
        "blob": blob,
        "flag": bool(variant % 2),
        "meta": {"tag": f"meta-{tag}-{variant}"},
        "tags": tags,
        "counts": _map_scalar(pairs),
        "day": None if variant % 2 == 1 else dt.date(2024, 1, 1 + (variant % 27)),
        "ts": dt.datetime(2024, 2, 1, 0, 0, variant, tzinfo=dt.UTC),
    }


def _initial_payload(rng: random.Random, idx: int) -> dict[str, Any]:
    payload = _dynamic_base_payload(rng, tag=f"init{idx}", variant=idx)
    # Untyped(null/list<null>) fields must be dropped on the first flush, then later acquire types.
    payload["late_int"] = None
    payload["late_list"] = []
    payload["meta"] = {"tag": payload["meta"]["tag"], "late_child": None}
    return {"id": f"ok-init-{idx}", **payload}


def _later_payload(rng: random.Random, idx: int, *, stage: str) -> dict[str, Any]:
    payload = _dynamic_base_payload(rng, tag=f"{stage}{idx}", variant=idx + 1)
    # Scores in this column are pinned float64 by the initial batch; ints must widen to float.
    if idx == 0:
        payload["score"] = rng.randint(-9, 9)
    payload["late_int"] = rng.randint(-500, 500) if idx == 0 else None
    payload["late_list"] = [rng.randint(-10, 10) for _ in range(idx + 1)]
    payload["meta"] = {
        "tag": payload["meta"]["tag"],
        "late_child": rng.randint(-99, 99) if idx == 0 else None,
    }
    if idx == 0 or rng.random() < 0.5:
        payload["note"] = f"note-{stage}-{idx}"
    if stage == "resume":
        payload["meta"]["resume_child"] = rng.randint(-77, 77)
        payload["resume_col"] = f"resumed-{rng.randint(0, 999)}"
    return {"id": f"ok-{stage}-{idx}", **payload}


def _conflict_payloads(base_payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for kind in _CONFLICT_KINDS:
        payload = copy.deepcopy(base_payload)
        if kind == "blob-string":
            payload["blob"] = "b"
        elif kind == "label-binary":
            payload["label"] = b"b"
        elif kind == "count-float":
            payload["count"] = 2.5
        elif kind == "count-bool":
            payload["count"] = True
        elif kind == "label-int":
            payload["label"] = 7
        elif kind == "meta-int-tag":
            payload["meta"] = {"tag": 123, "late_child": 5}
        else:
            raise AssertionError(kind)
        result[kind] = payload
    return result


def _expected_dynamic_payload(payload: dict[str, Any], *, stage: str) -> dict[str, Any]:
    expected: dict[str, Any] = {}
    for key, value in payload.items():
        if key == "id":
            continue
        if stage == "initial" and key in ("note", "late_int", "late_list", "resume_col"):
            continue
        if key == "score":
            expected[key] = float(value)
        elif key == "meta" and isinstance(value, dict) and stage == "initial":
            # In stage "initial", untyped null struct fields (late_child=None) are dropped by
            # without_untyped until a later stage establishes their concrete type.
            expected[key] = {k: _scalar_payload_kind(v) for k, v in value.items() if k != "late_child"}
        else:
            expected[key] = _scalar_payload_kind(value)
    return expected


_DYNAMIC_PADDED_BY_SCOPE: dict[str, set[str]] = {
    "": {"note", "late_int", "late_list", "resume_col"},
    "meta": {"late_child", "resume_child"},
}


def _assert_dynamic_value(
    expected: Any,
    actual: Any,
    path: str,
    *,
    scope: str = "",
) -> None:
    if expected is None:
        assert actual is None, f"{path}: expected None, got {actual!r}"
        return
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path}: expected dict, got {type(actual).__name__}"
        allowed_padded = _DYNAMIC_PADDED_BY_SCOPE.get(scope, set())
        for key, value in expected.items():
            assert key in actual, f"{path}: missing expected key {key!r} (got keys {sorted(actual)})"
            child_scope = f"{scope}.{key}" if scope else key
            _assert_dynamic_value(value, actual[key], f"{path}.{key}", scope=child_scope)
        for key, value in actual.items():
            if key not in expected:
                assert key in allowed_padded and value is None, (
                    f"{path}.{key}: unexpected key with value {value!r} (scope={scope!r})"
                )
        return
    if isinstance(expected, list):
        assert isinstance(actual, list), f"{path}: expected list, got {type(actual).__name__}"
        assert len(actual) == len(expected), f"{path}: length {len(actual)} != {len(expected)}"
        for i, (exp_item, act_item) in enumerate(zip(expected, actual, strict=True)):
            _assert_dynamic_value(exp_item, act_item, f"{path}[{i}]", scope=f"{scope}[]")
        return
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple), f"{path}: expected tuple, got {type(actual).__name__}"
        assert len(actual) == len(expected), f"{path}: tuple length {len(actual)} != {len(expected)}"
        for i, (exp_item, act_item) in enumerate(zip(expected, actual, strict=True)):
            _assert_dynamic_value(exp_item, act_item, f"{path}[{i}]", scope=f"{scope}[]")
        return
    # Strict type-sensitive scalar check: 1 != 1.0 != True.
    assert type(actual) is type(expected), (
        f"{path}: type mismatch expected {type(expected).__name__}({expected!r}), "
        f"got {type(actual).__name__}({actual!r})"
    )
    assert actual == expected, f"{path}: expected {expected!r}, got {actual!r}"


def _assert_all_nullable(dtype: pa.DataType, path: str) -> None:
    """Dynamic mode normalizes all Arrow-nullable fields to nullable=True (except map keys)."""
    if pa.types.is_struct(dtype):
        for f in dtype:
            assert f.nullable, f"{path}.{f.name}: expected nullable=True in dynamic mode"
            _assert_all_nullable(f.type, f"{path}.{f.name}")
    elif pa.types.is_list(dtype) or pa.types.is_large_list(dtype):
        assert dtype.value_field.nullable, f"{path}[]: expected nullable=True in dynamic mode"
        _assert_all_nullable(dtype.value_type, f"{path}[]")
    elif pa.types.is_map(dtype):
        assert dtype.item_field.nullable, f"{path}[].value: expected nullable=True in dynamic mode"
        _assert_all_nullable(dtype.item_type, f"{path}[].value")


def _run_dynamic_items(
    sink: ParquetSink,
    items: list[tuple[str, str, dict[str, Any], str]],
    *,
    stage: str,
    expected_valid: dict[str, dict[str, Any]],
    expected_rejected: set[str],
) -> int:
    """Process one buffered batch and flush it; returns the number of direct conflicts that
    must be demoted by `_salvage()`."""
    direct_conflicts = 0
    for item_kind, rid, payload, kind in items:
        record = {**payload, "id": rid, "error": None}
        if item_kind == "valid":
            expected_valid[rid] = _expected_dynamic_payload(payload, stage=stage)
            try:
                sink.probe(record)
            except (TypeError, ValueError, OverflowError) as exc:
                pytest.fail(f"{stage} valid row {rid} rejected: {exc}; payload={payload!r}")
            sink.append(record)
        elif item_kind == "probed-conflict":
            expected_rejected.add(rid)
            try:
                sink.probe(record)
            except (TypeError, ValueError, OverflowError) as exc:
                sink.append(error_row(rid, exc))
            else:
                pytest.fail(f"{stage} probe accepted kind-conflict row {rid} ({kind}): payload={payload!r}")
        else:
            assert item_kind == "direct-conflict"
            expected_rejected.add(rid)
            direct_conflicts += 1
            sink.append(record)  # deliberately unprobed: flush _salvage must demote it
        _assert_buffer_invariants(sink)
    sink.flush()
    _assert_buffer_invariants(sink)
    return direct_conflicts


def _assert_dynamic_state(
    out: str,
    expected_valid: dict[str, dict[str, Any]],
    expected_rejected: set[str],
    *,
    rows_demoted: int,
    expected_demotions: int,
) -> None:
    got = dict(read_output(out))
    accepted_conflicts = sorted(set(got) & expected_rejected)
    false_rejections = sorted(set(expected_valid) - set(got))
    unexpected_successes = sorted(set(got) - set(expected_valid) - expected_rejected)
    errors = dict(read_errors(out))
    missing_errors = sorted(expected_rejected - set(errors))
    unexpected_errors = sorted(set(errors) - expected_rejected)
    problems: list[str] = []
    if accepted_conflicts:
        problems.append(
            "kind-conflict rows accepted as successes: "
            + ", ".join(f"{rid}={got[rid]!r}" for rid in accepted_conflicts)
        )
    if false_rejections:
        problems.append(f"valid rows missing from output: {false_rejections}")
    if unexpected_successes:
        problems.append(f"unexpected success ids: {unexpected_successes}")
    if missing_errors:
        problems.append(f"rejected ids missing from error sidecar: {missing_errors}")
    if unexpected_errors:
        problems.append(f"unexpected error sidecar ids: {unexpected_errors}")
    if rows_demoted != expected_demotions:
        problems.append(f"rows_demoted={rows_demoted}, expected {expected_demotions}")
    assert not problems, "; ".join(problems)
    for rid, expected in expected_valid.items():
        if rid in got:
            _assert_dynamic_value(expected, got[rid], rid)
    sidecar_attempts = list(read_errors(out, unresolved_only=False))
    assert collections.Counter(rid for rid, _ in sidecar_attempts) == collections.Counter(
        {rid: 1 for rid in expected_rejected}
    )


@_SETTINGS
@given(plan=_DYNAMIC_PLAN)
def test_dynamic_schema_differential_oracle(plan: _DynamicPlan) -> None:
    """Valid schema-evolving rows are never rejected; every kind-conflict row is rejected by
    probe() AND demoted by _salvage() on direct unprobed append(); state survives resume."""
    rng = random.Random(plan.seed)
    expected_valid: dict[str, dict[str, Any]] = {}
    expected_rejected: set[str] = set()
    expected_demotions = 0
    with tempfile.TemporaryDirectory(prefix="arrow-oracle-dynamic-") as tmp:
        out = str(Path(tmp) / "out")
        sink = ParquetSink(
            out,
            flush_every=plan.flush_every,
            flush_bytes=plan.flush_bytes,
            read_workers=1,
        )

        # Stage 0: schema-pinning batch of valid rows.
        initial = [_initial_payload(rng, i) for i in range(plan.n_initial)]
        rng.shuffle(initial)
        for payload in initial:
            rid = payload["id"]
            expected_valid[rid] = _expected_dynamic_payload(payload, stage="initial")
            record = {**payload, "error": None}
            try:
                sink.probe(record)
            except (TypeError, ValueError, OverflowError) as exc:
                pytest.fail(f"initial schema-pinning row {rid} rejected: {exc}; payload={payload!r}")
            sink.append(record)
            _assert_buffer_invariants(sink)
        sink.flush()
        _assert_buffer_invariants(sink)

        # Stage 1: evolving valid rows interleaved with probed and direct kind-conflict rows.
        # The blob/string conflict shares a flush with a valid binary-blob row in its own batch:
        # Arrow's mixed bytes+str inference coerces "b" -> b"b", which must not bypass _salvage().
        later = [_later_payload(rng, i, stage="later") for i in range(plan.n_later)]
        conflict_base = _later_payload(rng, 0, stage="conflict_base")
        conflicts = _conflict_payloads(conflict_base)
        probed_items = [
            ("probed-conflict", f"bad-{kind}-probed", conflicts[kind], kind) for kind in _CONFLICT_KINDS
        ]
        batch_a = [
            ("valid", later[0]["id"], later[0], ""),
            (
                "direct-conflict",
                "bad-blob-string-direct",
                conflicts["blob-string"],
                "blob-string",
            ),
            *probed_items,
        ]
        rng.shuffle(batch_a)
        expected_demotions += _run_dynamic_items(
            sink,
            batch_a,
            stage="later",
            expected_valid=expected_valid,
            expected_rejected=expected_rejected,
        )
        batch_b: list[tuple[str, str, dict[str, Any], str]] = [
            ("valid", payload["id"], payload, "") for payload in later[1:]
        ]
        for kind in _CONFLICT_KINDS[1:]:
            batch_b.append(("direct-conflict", f"bad-{kind}-direct", conflicts[kind], kind))
        if batch_b:
            rng.shuffle(batch_b)
            expected_demotions += _run_dynamic_items(
                sink,
                batch_b,
                stage="later",
                expected_valid=expected_valid,
                expected_rejected=expected_rejected,
            )
        _assert_dynamic_state(
            out,
            expected_valid,
            expected_rejected,
            rows_demoted=sink.rows_demoted,
            expected_demotions=expected_demotions,
        )

        # Read-only fresh resume observes exact durable state before any new write.
        reader = ParquetSink(out, create=False, read_workers=1)
        assert reader.existing_ids(retry_errors=True) == set(expected_valid)
        assert reader.existing_ids(retry_errors=False) == set(expected_valid) | expected_rejected
        assert reader.error_only_ids == expected_rejected

        # Stage 2: a fresh create=False sink seeds its pin from disk, then accepts a new nested
        # field and new column while rejecting both probed and direct conflicts.
        resumed = ParquetSink(
            out,
            create=False,
            flush_every=plan.flush_every,
            flush_bytes=plan.flush_bytes,
            read_workers=1,
        )
        assert resumed.existing_ids(retry_errors=True) == set(expected_valid)
        resume_payload = _later_payload(rng, 0, stage="resume")
        resume_id = resume_payload["id"]
        resume_conflicts = _conflict_payloads(resume_payload)
        resume_batch_a = [
            ("valid", resume_id, resume_payload, ""),
            (
                "probed-conflict",
                "bad-resume-count-float-probed",
                resume_conflicts["count-float"],
                "count-float",
            ),
            (
                "direct-conflict",
                "bad-resume-blob-string-direct",
                resume_conflicts["blob-string"],
                "blob-string",
            ),
        ]
        rng.shuffle(resume_batch_a)
        resume_expected_demotions = _run_dynamic_items(
            resumed,
            resume_batch_a,
            stage="resume",
            expected_valid=expected_valid,
            expected_rejected=expected_rejected,
        )
        resume_batch_b: list[tuple[str, str, dict[str, Any], str]] = [
            (
                "direct-conflict",
                "bad-resume-count-bool-direct",
                resume_conflicts["count-bool"],
                "count-bool",
            ),
            (
                "direct-conflict",
                "bad-resume-meta-int-tag-direct",
                resume_conflicts["meta-int-tag"],
                "meta-int-tag",
            ),
        ]
        rng.shuffle(resume_batch_b)
        resume_expected_demotions += _run_dynamic_items(
            resumed,
            resume_batch_b,
            stage="resume",
            expected_valid=expected_valid,
            expected_rejected=expected_rejected,
        )
        assert resumed.rows_demoted == resume_expected_demotions

        final_demotions = expected_demotions + resume_expected_demotions
        _assert_dynamic_state(
            out,
            expected_valid,
            expected_rejected,
            rows_demoted=sink.rows_demoted + resumed.rows_demoted,
            expected_demotions=final_demotions,
        )

        final_reader = ParquetSink(out, create=False, read_workers=1)
        assert final_reader.existing_ids(retry_errors=True) == set(expected_valid)
        assert final_reader.existing_ids(retry_errors=False) == set(expected_valid) | expected_rejected
        assert final_reader.error_only_ids == expected_rejected

        # Every written part reads cleanly with independent PyArrow, matching exact physical
        # schema pins (including map and stage-specific struct types), dynamic nullability,
        # exact multiplicity, and type-sensitive physical values.
        expected_pinned_types: dict[str, pa.DataType] = {
            "id": pa.string(),
            "count": pa.int64(),
            "score": pa.float64(),
            "label": pa.string(),
            "blob": pa.binary(),
            "flag": pa.bool_(),
            "tags": pa.list_(pa.string()),
            "counts": pa.map_(pa.string(), pa.int64()),
            "day": pa.date32(),
            "ts": pa.timestamp("us", tz="UTC"),
            "note": pa.string(),
            "late_int": pa.int64(),
            "late_list": pa.list_(pa.int64()),
            "resume_col": pa.string(),
        }
        meta_stage_0 = pa.struct([pa.field("tag", pa.string(), nullable=True)])
        meta_stage_1 = pa.struct(
            [pa.field("tag", pa.string(), nullable=True), pa.field("late_child", pa.int64(), nullable=True)]
        )
        meta_stage_2 = pa.struct(
            [
                pa.field("tag", pa.string(), nullable=True),
                pa.field("late_child", pa.int64(), nullable=True),
                pa.field("resume_child", pa.int64(), nullable=True),
            ]
        )
        stage_0_cols = {
            "id",
            "count",
            "score",
            "label",
            "blob",
            "flag",
            "meta",
            "tags",
            "counts",
            "day",
            "ts",
        }
        stage_1_cols = stage_0_cols | {"note", "late_int", "late_list"}
        stage_2_cols = stage_1_cols | {"resume_col"}
        physical: collections.Counter[str] = collections.Counter()
        physical_rows: dict[str, dict[str, Any]] = {}
        parts = sorted(Path(out).glob("part-*.parquet"))
        assert parts
        for part in parts:
            table = pq.read_table(part)
            ids_in_part = table["id"].to_pylist()
            if any(rid.startswith("ok-resume-") for rid in ids_in_part):
                expected_meta, expected_cols = meta_stage_2, stage_2_cols
            elif any(rid.startswith("ok-later-") for rid in ids_in_part):
                expected_meta, expected_cols = meta_stage_1, stage_1_cols
            else:
                expected_meta, expected_cols = meta_stage_0, stage_0_cols
            assert set(table.schema.names) == expected_cols, (
                f"{part.name}: columns {set(table.schema.names)} != expected {expected_cols}"
            )
            for f in table.schema:
                assert f.nullable, f"{part.name}:{f.name} expected nullable=True in dynamic mode"
                _assert_all_nullable(f.type, f"{part.name}:{f.name}")
                if f.name == "meta":
                    assert f.type == expected_meta, f"{part.name}:meta got {f.type}, expected {expected_meta}"
                else:
                    assert f.type == expected_pinned_types[f.name], (
                        f"{part.name}:{f.name} got {f.type}, expected {expected_pinned_types[f.name]}"
                    )
            for row in table.to_pylist():
                rid = row["id"]
                physical[rid] += 1
                physical_rows[rid] = {k: v for k, v in row.items() if k != "id"}
        expected_counts = collections.Counter({rid: 1 for rid in expected_valid})
        assert physical == expected_counts
        for rid, expected in expected_valid.items():
            _assert_dynamic_value(expected, physical_rows[rid], f"physical[{rid}]")
        whole = pq.read_table(out)
        assert whole.num_rows == len(expected_valid)
        assert collections.Counter(whole["id"].to_pylist()) == expected_counts
        # Final part carries the full evolved dynamic schema including resume-stage additions.
        final_schema = pq.read_table(parts[-1]).schema
        assert set(final_schema.names) == set(expected_pinned_types) | {"meta"}
        assert final_schema.field("meta").type == meta_stage_2


def test_salvage_preserves_untyped_siblings_unprobed_resume_nested_binary_and_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Targeted salvage-lifecycle regressions:
    1. Forced salvage preserves valid sibling `[None, None]` / `[]` lists when another surviving
       row types the column (never silently replacing them with `None`).
    2. Fresh unprobed resume WITHOUT calling `existing_ids()` first seeds its pin on direct
       `append()` and rejects `str` into pinned `binary` (top-level and nested struct/list).
    3. Unpinned first-batch `str` vs `binary` conflict (top-level & nested) is rejected both via
       `probe()` and via direct unprobed `append()`.
    4. Failed write + extra append + partial commit after salvage preserves exact rows & weights."""
    # (1) Forced salvage preserves `[None, None]` and `[]` on valid sibling rows.
    out1 = tmp_path / "preserve_untyped"
    s1 = ParquetSink(out1, flush_every=10)
    s1.append({"id": "seed", "blob": b"init"})
    s1.flush()
    s1.append({"id": "ok-nulls", "blob": b"a", "items": [None, None], "empty": []})
    s1.append({"id": "bad-str", "blob": "not-bytes", "items": [99], "empty": ["x"]})
    s1.append({"id": "ok-typed", "blob": b"c", "items": [1], "empty": ["hi"]})
    s1.flush()
    got1 = dict(read_output(out1))
    assert got1["ok-nulls"]["items"] == [None, None]
    assert got1["ok-nulls"]["empty"] == []
    assert got1["ok-typed"]["items"] == [1]
    assert got1["ok-typed"]["empty"] == ["hi"]
    assert "bad-str" not in got1 and "bad-str" in dict(read_errors(out1))
    assert s1.rows_demoted == 1

    # (2) Fresh unprobed resume WITHOUT calling existing_ids() first catches top-level AND
    #     nested struct/list `str` into pinned `binary`.
    out2 = tmp_path / "unprobed_resume"
    s2a = ParquetSink(out2, flush_every=10)
    s2a.append({"id": "r0", "blob": b"ok", "nest": {"raw": b"k"}, "blobs": [b"m"]})
    s2a.flush()

    s2b = ParquetSink(out2, create=False, flush_every=10)
    # Deliberately do NOT call s2b.existing_ids() or s2b.probe() before direct append()!
    s2b.append({"id": "r1-ok", "blob": b"good", "nest": {"raw": b"x"}, "blobs": [b"y"]})
    s2b.append({"id": "r2-bad-top", "blob": "text", "nest": {"raw": b"x"}, "blobs": [b"y"]})
    s2b.append({"id": "r3-bad-struct", "blob": b"ok", "nest": {"raw": "text"}, "blobs": [b"y"]})
    s2b.append({"id": "r4-bad-list", "blob": b"ok", "nest": {"raw": b"x"}, "blobs": ["text"]})
    s2b.flush()
    got2 = dict(read_output(out2))
    errs2 = set(dict(read_errors(out2)))
    assert set(got2) == {"r0", "r1-ok"}
    assert errs2 == {"r2-bad-top", "r3-bad-struct", "r4-bad-list"}
    assert s2b.rows_demoted == 3

    # (3) Same unpinned first batch: `str` vs `binary` rejected both in probe() and direct append().
    out3 = tmp_path / "unpinned_same_batch"
    s3 = ParquetSink(out3, flush_every=10)
    s3.probe({"id": "u0", "blob": b"first", "nest": {"raw": b"a"}})
    s3.append({"id": "u0", "blob": b"first", "nest": {"raw": b"a"}})
    with pytest.raises((TypeError, ValueError)):
        s3.probe({"id": "u1-probed-top", "blob": "str", "nest": {"raw": b"a"}})
    with pytest.raises((TypeError, ValueError)):
        s3.probe({"id": "u2-probed-nest", "blob": b"ok", "nest": {"raw": "str"}})
    s3.append({"id": "u3-direct-top", "blob": "str", "nest": {"raw": b"a"}})
    s3.append({"id": "u4-direct-nest", "blob": b"ok", "nest": {"raw": "str"}})
    s3.flush()
    assert set(dict(read_output(out3))) == {"u0"}
    assert set(dict(read_errors(out3))) == {"u3-direct-top", "u4-direct-nest"}

    # (4) Failed write after salvage + extra conflicting row appended while _pending retries.
    out4 = tmp_path / "salvage_retry"
    s4 = ParquetSink(out4, flush_every=100, flush_bytes=10_000)
    s4.append({"id": "seed", "blob": b"s"})
    s4.flush()
    real_write = s4._write
    monkeypatch.setattr(s4, "_write", lambda *a, **k: (_ for _ in ()).throw(OSError("boom")))
    s4.append({"id": "good1", "blob": b"g" * 6000})
    s4.append({"id": "bad1", "blob": "not-bytes"})
    with pytest.raises(OSError, match="boom"):
        s4.flush()
    assert s4._pending is not None and s4.rows_demoted == 1
    _assert_buffer_invariants(s4)
    # Append valid + conflicting extra rows while _pending is retrying.
    s4.append({"id": "good2", "blob": b"h" * 100})
    s4.append({"id": "bad2", "blob": "still-not-bytes"})
    _assert_buffer_invariants(s4)
    monkeypatch.setattr(s4, "_write", real_write)
    s4.flush()
    _assert_buffer_invariants(s4)
    assert set(dict(read_output(out4))) == {"seed", "good1", "good2"}
    assert set(dict(read_errors(out4))) == {"bad1", "bad2"}
    assert s4.rows_demoted == 2

    # (5) Intra-row mixed str/bytes (including invalid UTF-8 bytes!) and non-str dict keys are
    #     rejected by BOTH probe() and direct append() so Arrow cannot silently coerce or write
    #     an unreadable Parquet part.
    out5 = tmp_path / "intra_row_mixed"
    s5 = ParquetSink(out5, flush_every=10)
    cyc_dict: dict[str, Any] = {"id": "cyc-dict"}
    cyc_dict["self"] = cyc_dict
    cyc_list: list[Any] = []
    cyc_list.append(cyc_list)
    deep_dict: dict[str, Any] = {"leaf": "ok"}
    for _ in range(280):
        deep_dict = {"n": deep_dict}

    bad_rows = [
        {"id": "mix-list-1", "a": [b"x", "y"]},
        {"id": "mix-list-2", "a": ["x", b"y"]},
        {"id": "mix-utf8", "d": {"a": ["✓", b"blob\x00\xff", "hello"]}},
        {"id": "mix-structs", "items": [{"x": "s"}, {"x": b"b"}]},
        {"id": "mix-nested-list", "a": [["s"], [b"b"]]},
        {"id": "mix-struct-list", "items": [{"x": ["s"]}, {"x": [b"b"]}]},
        {"id": "mix-deep-struct", "items": [{"x": {"y": "s"}}, {"x": {"y": b"b"}}]},
        {"id": "mix-memview", "a": [memoryview(b"x"), "y"]},
        {"id": "mix-buffer", "a": [pa.py_buffer(b"x"), "y"]},
        {"id": "mix-scalar", "a": [pa.scalar(b"x"), "y"]},
        {"id": "bad-key", "d": {"a": 1, b"b": 2}},
        cyc_dict,
        {"id": "cyc-list", "loop": cyc_list},
        {"id": "too-deep", "d": deep_dict},
    ]
    for br in bad_rows:
        with pytest.raises((TypeError, ValueError)):
            s5.probe(br)
        s5.append(br)
    # Shared diamond DAG stays O(depth) in check_dynamic_python_values (never exponential).
    from saturate.schema import check_dynamic_python_values

    dag: list[Any] = [b"a"]
    for _ in range(30):
        dag = [dag, dag]
    check_dynamic_python_values({"id": "dag", "x": dag})
    # Valid rows whose field names contain `.`, `[]`, or `""` must NOT false-positive collide!
    ok_tricky_keys = {
        "id": "ok-tricky-keys",
        "a": {"b": b"bytes-in-struct"},
        "a.b": "str-dotted-key",
        "c": [b"bytes-in-list"],
        "c[]": "str-bracket-key",
        "": {"x": "str-under-empty"},
        "x": b"bytes-top",
    }
    s5.probe(ok_tricky_keys)
    s5.append(ok_tricky_keys)
    s5.flush()
    got5 = dict(read_output(out5))
    assert set(got5) == {"ok-tricky-keys"}
    assert got5["ok-tricky-keys"]["a.b"] == "str-dotted-key"
    assert got5["ok-tricky-keys"]["a"] == {"b": b"bytes-in-struct"}
    assert got5["ok-tricky-keys"]["c[]"] == "str-bracket-key"
    assert got5["ok-tricky-keys"]["c"] == [b"bytes-in-list"]
    assert set(dict(read_errors(out5))) == {r["id"] for r in bad_rows}

    # (6) Per-column salvage rebuild: an unrelated [] + "x" clash in column `b` OR mixed
    #     pa.Scalar/Python in column `c` does NOT wipe preserved [None, None] values in column `a`
    #     or in a surviving struct column `m` that also has an all-null sibling field `u`.
    out6 = tmp_path / "per_col_salvage"
    s6 = ParquetSink(out6, flush_every=10)
    s6.append({"id": "seed", "blob": b"init"})
    s6.flush()
    s6.append(
        {
            "id": "r1",
            "blob": b"a",
            "a": [None, None],
            "b": [],
            "c": pa.scalar([1, 2], type=pa.list_(pa.int64())),
            "m": {"k": [None, None], "b": 1, "u": None},
        }
    )
    s6.append(
        {"id": "bad", "blob": "not-bytes", "a": [9], "b": "z", "c": [0], "m": {"k": [0], "b": 0, "u": None}}
    )
    s6.append({"id": "r2", "blob": b"b", "a": [1], "b": "x", "c": [3, 4], "m": {"k": [1], "b": 2, "u": None}})
    s6.flush()
    got6 = dict(read_output(out6))
    assert got6["r1"]["a"] == [None, None] and got6["r2"]["a"] == [1]
    assert got6["r1"]["b"] is None and got6["r2"]["b"] == "x"
    assert got6["r1"]["c"] == [1, 2] and got6["r2"]["c"] == [3, 4]
    # Struct field order differed (unified struct<b, k> vs rebuilt struct<k, b>) yet [None, None] survived!
    assert got6["r1"]["m"] == {"k": [None, None], "b": 1} and got6["r2"]["m"] == {"k": [1], "b": 2}
    assert "bad" in dict(read_errors(out6))

    # (8) In-place mutation of a nested list after probe() (same object identity) is still caught
    #     at flush() rather than silently coerced by PyArrow batch inference.
    out8 = tmp_path / "mutated_nested_after_probe"
    s8 = ParquetSink(out8, flush_every=10)
    inner: list[Any] = [b"x"]
    mut_rec: dict[str, Any] = {"id": "mut-bad", "a": inner}
    s8.probe(mut_rec)
    inner.append("y")  # in-place mutation of inner list after probe()!
    s8.append(mut_rec)
    s8.append({"id": "mut-ok", "a": [b"z"]})
    s8.flush()
    assert dict(read_output(out8)) == {"mut-ok": {"a": [b"z"]}}
    assert set(dict(read_errors(out8))) == {"mut-bad"}

    # (7) types_compatible rejects mismatched map keys_sorted consistently with fit().
    from saturate.schema import types_compatible

    m_sorted = pa.map_(pa.string(), pa.int64(), keys_sorted=True)
    m_unsorted = pa.map_(pa.string(), pa.int64(), keys_sorted=False)
    assert not types_compatible(m_sorted, m_unsorted)
    assert types_compatible(m_sorted, m_sorted)


# ---------------------------------------------------------------------------
# bench/live_checks.py::written() contract test
# ---------------------------------------------------------------------------


def _load_live_checks_module() -> Any:
    path = Path(__file__).resolve().parents[1] / "bench" / "live_checks.py"
    spec = importlib.util.spec_from_file_location("bench_live_checks", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_live_checks_written_matches_real_parquet_sink_output(tmp_path: Path) -> None:
    """`written()` must read the real 0.5 output layout: success-only part-*.parquet rows plus
    failures in __saturate/errors/err-*.jsonl, and detect empty replies."""
    live_checks = _load_live_checks_module()
    out = tmp_path / "out"
    sink = ParquetSink(out, flush_every=2)
    sink.append({"id": "ok-1", "reply": "hello", "error": None})
    sink.append({"id": "ok-2", "reply": "", "error": None})
    sink.append({"id": "ok-3", "reply": None, "error": None})
    sink.append({"id": "err-1", "error": "http 500: boom"})
    sink.append({"id": "err-2", "error": ""})
    # Also write a healed row (failed earlier, later succeeded) so unresolved_only=False is tested.
    sink.append({"id": "ok-1", "error": "transient failure before retry"})
    sink.flush()
    # The success part holds only successes; the error sidecar retains all 3 failure records.
    assert len(list(out.glob("part-*.parquet"))) >= 1
    assert list((out / ERRORS_DIR).glob("err-*.jsonl"))
    assert dict(read_output(out)) == {
        "ok-1": {"reply": "hello"},
        "ok-2": {"reply": ""},
        "ok-3": {"reply": None},
    }
    assert set(dict(read_errors(out))) == {"err-1", "err-2"}
    result = live_checks.written(str(out))
    assert result == {
        "rows": 3,
        "distinct_ids": 3,
        "error_rows": 3,
        "empty_replies": 2,
    }
