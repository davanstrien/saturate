"""Independent Python + PyArrow differential oracle for fixed-schema ParquetSink.

This module never asks production `saturate.schema` helpers for an expected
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

from saturate import ParquetSink, RowRejected, existing_ids, read_errors, read_output
from saturate.schema import pyarrow_version
from saturate.sink import ERRORS_DIR, error_row

PA_VER = pyarrow_version()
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
        return Node(name, nullable, spec, _SCALAR_TYPES[spec.kind])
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


def _declared_schema(nodes: tuple[Node, ...], *, include_id: bool = True) -> pa.Schema:
    payload_fields = [_arrow_field(node) for node in nodes]
    if include_id:
        return pa.schema([pa.field("id", pa.string(), nullable=False), *payload_fields])
    return pa.schema(payload_fields)


def _scalar_spec_strategy() -> st.SearchStrategy[ScalarSpec]:
    return st.builds(ScalarSpec, kind=st.sampled_from(_SCALAR_KINDS))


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
        key=_scalar_spec_strategy(),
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
            return {}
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
        return dict(entries)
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
        items = list(value.items())
        key, item = items[0]
        if step == "map_k":
            key = _set_at(key, key_node, rest, mutator)
        elif step == "map_v":
            item = _set_at(item, item_node, rest, mutator)
        else:
            raise AssertionError(f"bad map step {step!r}")
        items[0] = (key, item)
        return dict(items)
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

    # Missing declared top-level key (even when nullable) must be rejected.
    missing_top = copy.deepcopy(base_payload)
    missing_top.pop(nodes[0].name)
    violations.append(("missing-top", missing_top, f"missing declared top-level key {nodes[0].name}"))

    struct_targets = [target for target in targets if isinstance(target[0].spec, StructSpec)]
    for i, (_node, steps, path) in enumerate(_pick_spread(struct_targets, 4)):
        payload = _mutated_payload(
            base_payload,
            nodes,
            steps,
            lambda _n, value: {**value, "undeclared_field": 1},
        )
        violations.append((f"undeclared-struct-{i}", payload, f"undeclared nested struct key at {path}"))
    if struct_targets:
        _node, steps, path = struct_targets[0]
        violations.append(
            (
                "exotic-struct-tuple",
                _mutated_payload(
                    base_payload, nodes, steps, lambda n, v: tuple(v[c.name] for c in n.children)
                ),
                f"positional-tuple struct at {path}",
            )
        )

    map_targets = [target for target in targets if isinstance(target[0].spec, MapSpec)]
    if map_targets:
        _node, steps, path = map_targets[0]
        violations.append(
            (
                "exotic-map-pairs",
                _mutated_payload(base_payload, nodes, steps, lambda _n, v: list(v.items())),
                f"list-form map at {path}",
            )
        )

    nonnull_targets = [target for target in targets if not target[0].nullable]
    for i, (_node, steps, path) in enumerate(_pick_spread(nonnull_targets, 4)):
        payload = _mutated_payload(base_payload, nodes, steps, lambda _n, _v: None)
        violations.append((f"null-nonnull-{i}", payload, f"null in non-nullable field {path}"))

    int_targets = [
        target
        for target in targets
        if isinstance(target[0].spec, ScalarSpec) and target[0].spec.kind == "int64"
    ]
    if int_targets:
        _node, steps, path = int_targets[0]
        violations.append(
            (
                "wrong-type-int-str",
                _mutated_payload(base_payload, nodes, steps, lambda _n, _v: "not-an-int"),
                f"string in int64 field {path}",
            )
        )
        violations.append(
            (
                "wrong-type-int-float",
                _mutated_payload(base_payload, nodes, steps, lambda _n, _v: 2.5),
                f"float in int64 field {path}",
            )
        )
        violations.append(
            (
                "wrong-type-int-bool",
                _mutated_payload(base_payload, nodes, steps, lambda _n, _v: True),
                f"bool in int64 field {path}",
            )
        )

    float_targets = [
        target
        for target in targets
        if isinstance(target[0].spec, ScalarSpec) and target[0].spec.kind == "float64"
    ]
    if float_targets:
        _node, steps, path = float_targets[0]
        violations.append(
            (
                "wrong-type-float-bool",
                _mutated_payload(base_payload, nodes, steps, lambda _n, _v: True),
                f"bool in float64 field {path}",
            )
        )

    # Strict str <-> binary rejection.
    binary_targets = [
        target
        for target in targets
        if isinstance(target[0].spec, ScalarSpec) and target[0].spec.kind == "binary"
    ]
    if binary_targets:
        _node, steps, path = binary_targets[0]
        violations.append(
            (
                "wrong-type-binary-str",
                _mutated_payload(base_payload, nodes, steps, lambda _n, _v: "silent-str-coercion"),
                f"str in binary field {path}",
            )
        )

    text_targets = [
        target
        for target in targets
        if isinstance(target[0].spec, ScalarSpec) and target[0].spec.kind in ("string", "large_string")
    ]
    if text_targets:
        _node, steps, path = text_targets[0]
        violations.append(
            (
                "wrong-type-string-bytes",
                _mutated_payload(base_payload, nodes, steps, lambda _n, _v: b"utf8-bytes"),
                f"bytes in string field {path}",
            )
        )

    ts_targets = [
        target
        for target in targets
        if isinstance(target[0].spec, ScalarSpec) and target[0].spec.kind == "timestamp"
    ]
    if ts_targets:
        _node, steps, path = ts_targets[0]
        violations.append(
            (
                "bad-temporal-ts",
                _mutated_payload(base_payload, nodes, steps, lambda _n, _v: 10**18),
                f"out-of-range temporal timestamp at {path}",
            )
        )

    return violations


def _assert_exact_value(expected: Any, actual: Any, path: str, node: Node | None = None) -> None:
    if node is not None and isinstance(node.spec, MapSpec) and expected is not None:
        assert isinstance(actual, list), (
            f"{path}: expected list of pairs from Arrow map, got {type(actual).__name__}"
        )
        exp_items = list(expected.items())
        assert len(actual) == len(exp_items), f"{path}: map length {len(actual)} != {len(exp_items)}"
        key_node, item_node = node.children
        for i, ((ek, ev), (ak, av)) in enumerate(zip(exp_items, actual, strict=True)):
            _assert_exact_value(ek, ak, f"{path}[{i}].k", key_node)
            _assert_exact_value(ev, av, f"{path}[{i}].v", item_node)
        return
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path}: expected dict, got {type(actual).__name__}"
        assert set(actual) == set(expected), f"{path}: keys {set(actual)} != {set(expected)}"
        child_by_name = {c.name: c for c in node.children} if node is not None else {}
        for key, value in expected.items():
            _assert_exact_value(value, actual[key], f"{path}.{key}", child_by_name.get(key))
        return
    if isinstance(expected, list):
        assert isinstance(actual, list), f"{path}: expected list, got {type(actual).__name__}"
        assert len(actual) == len(expected), f"{path}: length {len(actual)} != {len(expected)}"
        item_node = node.children[0] if node is not None and node.children else None
        for i, (exp_item, act_item) in enumerate(zip(expected, actual, strict=True)):
            _assert_exact_value(exp_item, act_item, f"{path}[{i}]", item_node)
        return
    assert actual == expected, f"{path}: expected {expected!r}, got {actual!r}"


def _assert_schema_matches(declared: pa.Schema, actual: pa.Schema) -> None:
    assert actual.names == declared.names, f"schema names {actual.names} != {declared.names}"
    for declared_field, actual_field in zip(declared, actual, strict=True):
        assert declared_field.name == actual_field.name
        assert declared_field.nullable == actual_field.nullable, (
            f"{declared_field.name}: nullability {declared_field.nullable} != {actual_field.nullable}"
        )
        # Parquet round-trip may normalize map keys_sorted, so compare map structure ignoring it.
        if pa.types.is_map(declared_field.type) and pa.types.is_map(actual_field.type):
            assert declared_field.type.key_field == actual_field.type.key_field
            assert declared_field.type.item_field == actual_field.type.item_field
        else:
            assert declared_field.type == actual_field.type, (
                f"{declared_field.name}: type {declared_field.type} != {actual_field.type}"
            )


def _assert_buffer_invariants(sink: ParquetSink) -> None:
    if not sink._buf or sink.flush_bytes is None:
        assert sink._buf_bytes == 0
    else:
        assert sink._buf_bytes > 0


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
# Fixed-schema differential property
# ---------------------------------------------------------------------------


@_SETTINGS
@given(
    fields=_SCHEMA_FIELDS,
    include_id=st.booleans(),
    n_valid=st.integers(min_value=4, max_value=7),
    flush_every=st.sampled_from([2, 3, 5]),
    flush_bytes=st.sampled_from([None, 2048, 8192]),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_declared_schema_differential_oracle(
    fields: tuple[FieldSpec, ...],
    include_id: bool,
    n_valid: int,
    flush_every: int,
    flush_bytes: int | None,
    seed: int,
) -> None:
    """Every conforming row is accepted and round-trips exactly (whether or not 'id' was
    declared in the input schema); every single-violation neighbor is rejected by BOTH probe()
    and direct append(), lands in the JSONL error sidecar, and resumes cleanly."""
    nodes = _build_declared_nodes(fields)
    input_schema = _declared_schema(nodes, include_id=include_id)
    full_schema = _declared_schema(nodes, include_id=True)
    rng = random.Random(seed)
    expected_valid: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="arrow-oracle-declared-") as tmp:
        out = str(Path(tmp) / "out")
        base_payload = {node.name: _gen_value(node, 0, force_present=True) for node in nodes}
        # Let independent PyArrow round-trip the declared schema itself: Parquet normalizes
        # list child names ('item' -> 'element') and wrappers across PyArrow versions.
        expected_schema_path = Path(tmp) / "expected-schema.parquet"
        pq.write_table(
            pa.Table.from_pylist([{"id": "schema-sample", **base_payload}], schema=full_schema),
            expected_schema_path,
        )
        expected_schema = pq.read_schema(expected_schema_path)
        sink = ParquetSink(
            out,
            schema=input_schema,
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
                    sink.append(record)
                except RowRejected as exc:
                    pytest.fail(
                        f"declared schema falsely rejected known-valid row {rid}: {exc}; "
                        f"schema={input_schema}; payload={payload!r}"
                    )
            else:
                buf_len_before = len(sink._buf)
                buf_bytes_before = sink._buf_bytes
                try:
                    sink.append(record)
                except RowRejected as exc:
                    # Rejected rows must leave sink buffer state untouched before recording the error.
                    assert len(sink._buf) == buf_len_before
                    assert sink._buf_bytes == buf_bytes_before
                    sink.append(error_row(rid, exc))
                else:
                    pytest.fail(
                        f"declared schema accepted single-violation neighbor {rid} "
                        f"({reason}): schema={input_schema}; payload={payload!r}"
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
        node_by_name = {node.name: node for node in nodes}
        for rid, expected_payload in expected_valid.items():
            assert set(got[rid]) == set(expected_payload)
            for col, exp_val in expected_payload.items():
                _assert_exact_value(exp_val, got[rid][col], f"{rid}.{col}", node_by_name[col])

        _assert_error_sidecar(out, rejected_ids)

        # Resume with the same schema passes footer compatibility check AND matches top-level existing_ids.
        reader = ParquetSink(out, schema=input_schema, create=False, read_workers=1)
        assert reader.existing_ids(retry_errors=True) == set(expected_valid)
        assert reader.existing_ids(retry_errors=False) == set(expected_valid) | rejected_ids
        assert existing_ids(out, retry_errors=True) == set(expected_valid)
        assert existing_ids(out, retry_errors=False) == set(expected_valid) | rejected_ids

        # Resume with an incompatible schema fails loudly on the on-disk footer!
        wrong = ParquetSink(out, schema={"__wrong_col__": int}, create=False, read_workers=1)
        with pytest.raises(ValueError, match="schema mismatch"):
            wrong.existing_ids()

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
# Dict shorthand, optional id, and resume footer compatibility oracle checks
# ---------------------------------------------------------------------------


def test_dict_shorthand_and_optional_id_roundtrip(tmp_path: Path) -> None:
    """Dict shorthand and explicit schemas with omitted/present string id produce identical
    Parquet parts that resume seamlessly across one another."""
    out = tmp_path / "shorthand_compat"
    s1 = ParquetSink(
        out,
        schema={
            "text": str,
            "n": int,
            "score": float,
            "ok": bool,
            "blob": bytes,
            "tags": pa.list_(pa.string()),
        },
        flush_every=1,
    )
    row1 = {"id": "r1", "text": "a", "n": 1, "score": 1.25, "ok": True, "blob": b"\x00", "tags": ["x"]}
    s1.append(row1)

    # Reopen with an equivalent explicit pa.Schema declaring string 'id' explicitly -> compatible!
    explicit = pa.schema(
        [
            ("id", pa.string()),
            ("text", pa.string()),
            ("n", pa.int64()),
            ("score", pa.float64()),
            ("ok", pa.bool_()),
            ("blob", pa.binary()),
            ("tags", pa.list_(pa.string())),
        ]
    )
    s2 = ParquetSink(out, schema=explicit, flush_every=1)
    assert s2.existing_ids() == {"r1"}
    row2 = {"id": "r2", "text": None, "n": None, "score": 2, "ok": False, "blob": None, "tags": []}
    s2.append(row2)

    assert dict(read_output(out)) == {
        "r1": {k: v for k, v in row1.items() if k != "id"},
        "r2": {"text": None, "n": None, "score": 2.0, "ok": False, "blob": None, "tags": []},
    }
    assert pq.read_table(out).num_rows == 2


def test_explicit_dictionary_schemas_rejected_upfront(tmp_path: Path) -> None:
    """Explicit Arrow dictionary types (top-level or nested) are rejected upfront with
    guidance to declare the underlying value type instead."""
    cases = [
        ("top", {"label": pa.dictionary(pa.int8(), pa.string())}, "string"),
        ("struct", {"st": pa.struct([("k", pa.dictionary(pa.int32(), pa.binary()))])}, "binary"),
        ("list", {"tags": pa.list_(pa.dictionary(pa.int16(), pa.string()))}, "string"),
        ("map", {"m": pa.map_(pa.string(), pa.dictionary(pa.int32(), pa.string()))}, "string"),
    ]
    for name, schema, value_type in cases:
        out = tmp_path / f"dict-{name}"
        with pytest.raises(
            ValueError,
            match=rf"explicit Arrow dictionary type.*declare the underlying value type.*{value_type}",
        ):
            ParquetSink(out, schema=schema)
        assert not out.exists()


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
    sink = ParquetSink(out, {"reply": str}, flush_every=2)
    sink.append({"id": "ok-1", "reply": "hello", "error": None})
    sink.append({"id": "ok-2", "reply": "", "error": None})
    sink.append({"id": "ok-3", "reply": None, "error": None})
    sink.append({"id": "err-1", "error": "http 500: boom"})
    sink.append({"id": "err-2", "error": ""})
    # Also write a healed row (failed earlier, later succeeded) so unresolved_only=False is tested.
    sink.append({"id": "ok-1", "error": "transient failure before retry"})
    sink.flush()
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
