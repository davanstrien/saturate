"""Type rules for ParquetSink: what a pinned column may hold and the type its values are stored
as (dynamic mode), and which record keys a declared schema lacks (declared mode).

ParquetSink owns the pin (the schema the first parts fixed) and calls these pure functions to
check each row against it. Nothing here does I/O or holds state.
"""

from __future__ import annotations

import re

import pyarrow as pa

_PA_VER_RE = re.compile(r"^(\d+)\.(\d+)(?:\.(\d+))?(.*)$")
_FINAL_SUFFIX_RE = re.compile(r"^(?:\.post\d+)?(?:\+.*)?$")


def pyarrow_version() -> tuple[int, int]:
    """Numeric `(major, minor)` of installed PyArrow, treating prerelease/dev builds
    (e.g. `26.0.0.dev0`, `26.0.0rc1`) conservatively as preceding their target release,
    and returning `(0, 0)` when unparseable."""
    match = _PA_VER_RE.match((pa.__version__ or "").strip())
    if not match:
        return (0, 0)
    major, minor = int(match.group(1)), int(match.group(2))
    patch = int(match.group(3)) if match.group(3) is not None else 0
    suffix = match.group(4)
    if suffix and not _FINAL_SUFFIX_RE.match(suffix):
        # Prerelease/dev build precedes major.minor.patch: only count the prior finalized series.
        if patch > 0:
            return (major, minor)
        if minor > 0:
            return (major, minor - 1)
        return (major - 1, 999) if major > 0 else (0, 0)
    return (major, minor)


def is_list(arrow_type: pa.DataType) -> bool:
    return pa.types.is_list(arrow_type) or pa.types.is_large_list(arrow_type)


def is_nested(arrow_type: pa.DataType) -> bool:
    return pa.types.is_struct(arrow_type) or is_list(arrow_type)


def _is_sequence(arrow_type: pa.DataType) -> bool:
    """List-like Arrow types whose items live in `.value_type` / `.value_field`."""
    return (
        is_list(arrow_type)
        or pa.types.is_fixed_size_list(arrow_type)
        or pa.types.is_list_view(arrow_type)
        or pa.types.is_large_list_view(arrow_type)
    )


def _unwrap_type(arrow_type: pa.DataType) -> pa.DataType:
    """Unwrap schema-level wrappers (`BaseExtensionType` -> `storage_type`, `dictionary` ->
    `value_type`), preserving the outer field's nullability at the call site."""
    while True:
        if isinstance(arrow_type, pa.BaseExtensionType):
            arrow_type = arrow_type.storage_type
        elif pa.types.is_dictionary(arrow_type):
            arrow_type = arrow_type.value_type
        else:
            return arrow_type


def is_untyped(arrow_type: pa.DataType) -> bool:
    """A type with no typed leaf (null, list<null>, fixed_size_list<null>, map<K, null>,
    struct<>, ...): inferred from values that carry no information, so it can never be a pin —
    a later real value must be free to set it."""
    if pa.types.is_null(arrow_type):
        return True
    if is_list(arrow_type) or pa.types.is_fixed_size_list(arrow_type):
        return is_untyped(arrow_type.value_type)
    if pa.types.is_map(arrow_type):
        return is_untyped(arrow_type.item_type)
    if pa.types.is_struct(arrow_type):
        return all(is_untyped(field.type) for field in arrow_type)
    return False


def _field_with_type(field: pa.Field, arrow_type: pa.DataType, *, force_nullable: bool) -> pa.Field:
    return pa.field(field.name, arrow_type, nullable=True if force_nullable else field.nullable)


def without_untyped(arrow_type: pa.DataType, *, force_nullable: bool = False) -> pa.DataType | None:
    """`arrow_type` with every untyped field removed, or None when nothing typed is left: a
    struct field only ever seen as None (or as empty lists) is dropped, and so is a struct left
    with no field. This is the type a parquet file stores and the pin holds. A null type is never
    written, because a later file that types the field cannot be read beside it
    (pq.read_table(dir) cannot cast string to null). With `force_nullable=True` (dynamic mode),
    every field that Arrow permits to be nullable is normalized to `nullable=True` so resuming a
    declared non-nullable output dynamically never fails when padding absent fields."""
    if pa.types.is_null(arrow_type):
        return None
    if is_list(arrow_type):
        item = without_untyped(arrow_type.value_type, force_nullable=force_nullable)
        if item is None:
            return None
        item_field = _field_with_type(arrow_type.value_field, item, force_nullable=force_nullable)
        return pa.large_list(item_field) if pa.types.is_large_list(arrow_type) else pa.list_(item_field)
    if pa.types.is_struct(arrow_type):
        fields = [
            _field_with_type(f, typed, force_nullable=force_nullable)
            for f in arrow_type
            if (typed := without_untyped(f.type, force_nullable=force_nullable)) is not None
        ]
        return pa.struct(fields) if fields else None
    if pa.types.is_fixed_size_list(arrow_type):
        item = without_untyped(arrow_type.value_type, force_nullable=force_nullable)
        if item is None:
            return None
        return pa.list_(
            _field_with_type(arrow_type.value_field, item, force_nullable=force_nullable),
            arrow_type.list_size,
        )
    if pa.types.is_map(arrow_type):
        item = without_untyped(arrow_type.item_type, force_nullable=force_nullable)
        if item is None:
            return None
        # Arrow requires map keys to stay non-nullable; normalize only the item field.
        return pa.map_(
            arrow_type.key_field,
            _field_with_type(arrow_type.item_field, item, force_nullable=force_nullable),
            keys_sorted=arrow_type.keys_sorted,
        )
    return arrow_type


def without_untyped_schema(schema: pa.Schema, *, force_nullable: bool = False) -> pa.Schema:
    """`schema` with its untyped columns dropped and the untyped fields removed from the rest
    (`without_untyped`)."""
    fields = [
        _field_with_type(f, typed, force_nullable=force_nullable)
        for f in schema
        if (typed := without_untyped(f.type, force_nullable=force_nullable)) is not None
    ]
    return pa.schema(fields)


def parquet_type_issue(
    path: str,
    arrow_type: pa.DataType,
    *,
    nullable: bool = True,
    nullable_ancestor: bool = False,
    allow_top_empty_struct: bool = False,
    pa_ver: tuple[int, int] | None = None,
) -> str | None:
    """Return an actionable diagnostic if `arrow_type` cannot be written to Parquet and read
    back cleanly via PyArrow on this runtime, else None."""
    ver = pyarrow_version() if pa_ver is None else pa_ver

    unwrapped = _unwrap_type(arrow_type)
    if unwrapped != arrow_type:
        return parquet_type_issue(
            path,
            unwrapped,
            nullable=nullable,
            nullable_ancestor=nullable_ancestor,
            allow_top_empty_struct=False,
            pa_ver=ver,
        )

    if pa.types.is_fixed_size_list(arrow_type):
        if arrow_type.list_size == 0:
            return (
                f"{path}: {arrow_type} (list_size=0) cannot be read back from Parquet in "
                f"PyArrow {pa.__version__}; use variable-length pa.list_(T) "
                "(or datasets.List without length)"
            )
        if not nullable and nullable_ancestor:
            return (
                f"{path}: non-nullable {arrow_type} inside a nullable container cannot be read "
                f"back from Parquet on PyArrow {pa.__version__}; make the field nullable "
                "(nullable=True) or use variable-length pa.list_(T)"
            )
        if ver < (26, 0):
            return (
                f"{path}: {arrow_type} cannot be read back from Parquet with null values "
                f"on PyArrow {pa.__version__} (<26); use variable-length pa.list_(T) "
                "(or datasets.List without length) or upgrade to PyArrow >=26"
            )

    if pa.types.is_union(arrow_type):
        return f"{path}: {arrow_type} (Arrow union) cannot be written to Parquet"
    if pa.types.is_run_end_encoded(arrow_type):
        return f"{path}: {arrow_type} (run-end encoded) cannot be written to Parquet"
    if pa.types.is_interval(arrow_type):
        return f"{path}: {arrow_type} (interval) cannot be written to Parquet"
    if pa.types.is_fixed_size_binary(arrow_type) and arrow_type.byte_width == 0:
        return f"{path}: {arrow_type} (zero-width fixed-size binary) cannot be written to Parquet"
    if (pa.types.is_list_view(arrow_type) or pa.types.is_large_list_view(arrow_type)) and ver < (25, 0):
        return (
            f"{path}: {arrow_type} cannot be written to Parquet on PyArrow {pa.__version__} "
            "(<25); use pa.list_(T) or upgrade to PyArrow >=25"
        )

    child_ancestor = nullable_ancestor or nullable
    if pa.types.is_struct(arrow_type):
        if len(arrow_type) == 0:
            if not allow_top_empty_struct:
                return f"{path}: {arrow_type} has an empty struct, which parquet cannot store"
            return None
        names = [field.name for field in arrow_type]
        if len(names) != len(set(names)):
            dups = sorted({name for name in names if names.count(name) > 1})
            return (
                f"{path}: {arrow_type} has a struct with a repeated field name ({dups}), "
                "which cannot be read back as Python dicts"
            )
        for field in arrow_type:
            issue = parquet_type_issue(
                f"{path}.{field.name}",
                field.type,
                nullable=field.nullable,
                nullable_ancestor=child_ancestor,
                allow_top_empty_struct=False,
                pa_ver=ver,
            )
            if issue is not None:
                return issue
        return None

    if pa.types.is_map(arrow_type):
        entries = arrow_type.field(0)
        if arrow_type.key_field.name == arrow_type.item_field.name:
            return (
                f"{path}: {arrow_type} has a map entry struct with a repeated field name "
                f"([{arrow_type.key_field.name!r}]), which cannot be read back as Python dicts"
            )
        map_ancestor = child_ancestor or entries.nullable
        for field in (arrow_type.key_field, arrow_type.item_field):
            issue = parquet_type_issue(
                f"{path}[].{field.name}",
                field.type,
                nullable=field.nullable,
                nullable_ancestor=map_ancestor,
                allow_top_empty_struct=False,
                pa_ver=ver,
            )
            if issue is not None:
                return issue
        return None

    for i in range(arrow_type.num_fields):
        child = arrow_type.field(i)
        child_path = f"{path}[]" if arrow_type.num_fields == 1 else f"{path}.{child.name}"
        issue = parquet_type_issue(
            child_path,
            child.type,
            nullable=child.nullable,
            nullable_ancestor=child_ancestor,
            allow_top_empty_struct=False,
            pa_ver=ver,
        )
        if issue is not None:
            return issue
    return None


def validate_parquet_schema(
    schema: pa.Schema,
    *,
    exc_type: type[Exception] = ValueError,
    prefix: str = "",
) -> None:
    """Validate every field of `schema` for Parquet write + PyArrow read-back safety."""
    for field in schema:
        issue = parquet_type_issue(
            field.name,
            field.type,
            nullable=field.nullable,
            nullable_ancestor=False,
            allow_top_empty_struct=False,
        )
        if issue is not None:
            raise exc_type(f"{prefix}{issue}")


def has_temporal_leaf(arrow_type: pa.DataType) -> bool:
    """Whether `arrow_type` contains a date/time/timestamp/duration leaf whose Python
    materialization (`to_pylist()`) can fail on out-of-range values or missing pandas."""
    arrow_type = _unwrap_type(arrow_type)
    if (
        pa.types.is_timestamp(arrow_type)
        or pa.types.is_date(arrow_type)
        or pa.types.is_time(arrow_type)
        or pa.types.is_duration(arrow_type)
    ):
        return True
    return any(has_temporal_leaf(arrow_type.field(i).type) for i in range(arrow_type.num_fields))


def check_temporal_array(column: str, values: pa.Array | pa.ChunkedArray) -> None:
    """Verify temporal values materialize cleanly to Python objects (`to_pylist()`)."""
    if not has_temporal_leaf(values.type):
        return
    try:
        values.to_pylist()
    except Exception as e:
        raise ValueError(f"{column}: temporal value cannot be read back as a Python object: {e}") from e


def check_python_materializable(table: pa.Table) -> None:
    """Verify any temporal column in `table` can round-trip through `to_pylist()`."""
    for i, field in enumerate(table.schema):
        if has_temporal_leaf(field.type):
            check_temporal_array(field.name, table.column(i))


def _field_has_non_nullable(field: pa.Field) -> bool:
    if not field.nullable:
        return True
    dtype = _unwrap_type(field.type)
    return any(_field_has_non_nullable(dtype.field(i)) for i in range(dtype.num_fields))


def has_non_nullable(schema: pa.Schema) -> bool:
    """Whether `schema` declares any non-nullable field at top level or nested depth."""
    return any(_field_has_non_nullable(field) for field in schema)


def _check_non_nullable_array(path: str, field: pa.Field, arr: pa.Array) -> None:
    if not field.nullable and arr.null_count > 0:
        raise ValueError(f"{path}: declared non-nullable but contains null")
    if len(arr) == 0 or arr.null_count == len(arr):
        return
    dtype = field.type
    if isinstance(dtype, pa.BaseExtensionType):
        assert isinstance(arr, pa.ExtensionArray)
        _check_non_nullable_array(path, pa.field(field.name, dtype.storage_type, nullable=True), arr.storage)
        return
    if pa.types.is_dictionary(dtype):
        assert isinstance(arr, pa.DictionaryArray)
        valid = arr.drop_null() if arr.null_count > 0 else arr
        _check_non_nullable_array(
            path,
            pa.field(field.name, dtype.value_type, nullable=field.nullable),
            valid.dictionary_decode(),
        )
        return
    if pa.types.is_struct(dtype):
        assert isinstance(arr, pa.StructArray)
        valid = arr.filter(arr.is_valid()) if arr.null_count > 0 else arr
        if len(valid) == 0:
            return
        for i, child_field in enumerate(dtype):
            _check_non_nullable_array(f"{path}.{child_field.name}", child_field, valid.field(i))
        return
    if pa.types.is_map(dtype):
        assert isinstance(arr, pa.MapArray)
        valid = arr.drop_null() if arr.null_count > 0 else arr
        if len(valid) == 0:
            return
        start = valid.offsets[0].as_py()
        end = valid.offsets[len(valid)].as_py()
        entries = valid.values.slice(start, end - start)
        if len(entries) == 0:
            return
        _check_non_nullable_array(f"{path}[].{dtype.key_field.name}", dtype.key_field, entries.field(0))
        _check_non_nullable_array(f"{path}[].{dtype.item_field.name}", dtype.item_field, entries.field(1))
        return
    if _is_sequence(dtype):
        valid = arr.drop_null() if arr.null_count > 0 else arr
        if len(valid) == 0:
            return
        child_field = dtype.value_field
        _check_non_nullable_array(f"{path}[]", child_field, valid.flatten())


def check_non_nullable(table: pa.Table) -> None:
    """Verify non-nullable fields in `table` contain no nulls (PyArrow `from_pylist` defers
    this check until `pq.write_table`)."""
    for i, field in enumerate(table.schema):
        if not _field_has_non_nullable(field):
            continue
        for chunk in table.column(i).chunks:
            _check_non_nullable_array(field.name, field, chunk)


def check_storable(column: str, arrow_type: pa.DataType) -> None:
    """Raise TypeError when Parquet cannot store and read back values of `arrow_type`."""
    issue = parquet_type_issue(
        column,
        arrow_type,
        nullable=True,
        nullable_ancestor=False,
        allow_top_empty_struct=True,
    )
    if issue is not None:
        raise TypeError(issue)


def _is_number(arrow_type: pa.DataType) -> bool:
    return pa.types.is_integer(arrow_type) or pa.types.is_floating(arrow_type)  # bool is not an integer here


def _is_text(arrow_type: pa.DataType) -> bool:
    return pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type)


def _is_bytes(arrow_type: pa.DataType) -> bool:
    return pa.types.is_binary(arrow_type) or pa.types.is_large_binary(arrow_type)


SCALAR_KINDS = (
    pa.types.is_decimal,
    pa.types.is_timestamp,
    pa.types.is_date,
    pa.types.is_time,
    pa.types.is_duration,
    pa.types.is_boolean,
    _is_text,
    _is_bytes,
)


def same_kind(value_type: pa.DataType, pinned_type: pa.DataType) -> bool:
    """Whether scalar values of `value_type` may be stored in a column pinned to `pinned_type`:
    the same kind of thing, with the value-level check left to a safe cast (2 fits int32; 0.5
    into int64 is refused by the cast). Kinds never cross: a float into an int column, an int
    into a string column, a bool into an int column are conflicts, because a cast there
    rewrites the value rather than records it."""
    if _is_number(value_type) and _is_number(pinned_type):
        return not (pa.types.is_floating(value_type) and pa.types.is_integer(pinned_type))
    return any(kind(value_type) and kind(pinned_type) for kind in SCALAR_KINDS)


def types_compatible(left: pa.DataType, right: pa.DataType) -> bool:
    """Whether two dynamic Arrow types can widen into one shared column without cross-kind
    coercion (notably rejecting PyArrow's permissive `string` + `binary` -> `binary` merge,
    at top level or nested inside structs, lists, or maps)."""
    if left == right or pa.types.is_null(left) or pa.types.is_null(right):
        return True
    if pa.types.is_struct(left) and pa.types.is_struct(right):
        right_fields = {f.name: f.type for f in right}
        return all(types_compatible(f.type, right_fields[f.name]) for f in left if f.name in right_fields)
    if is_list(left) and is_list(right):
        return types_compatible(left.value_type, right.value_type)
    if pa.types.is_fixed_size_list(left) and pa.types.is_fixed_size_list(right):
        return left.list_size == right.list_size and types_compatible(left.value_type, right.value_type)
    if pa.types.is_map(left) and pa.types.is_map(right):
        return (
            left.key_type == right.key_type
            and left.keys_sorted == right.keys_sorted
            and types_compatible(left.item_type, right.item_type)
        )
    return same_kind(left, right) or same_kind(right, left)


def _format_path(path: tuple[str | None, ...]) -> str:
    parts: list[str] = []
    for seg in path:
        if seg is None:
            parts.append("[]")
        elif not parts:
            parts.append(seg)
        else:
            parts.append(f".{seg}")
    return "".join(parts)


def _check_text_bytes_value(
    value: object,
    path: tuple[str | None, ...],
    seen: dict[tuple[str | None, ...], str],
    active: set[int],
    done: set[tuple[int, tuple[str | None, ...]]],
    keepalive: dict[int, object],
    depth: int,
) -> None:
    """Reject Python containers that PyArrow C++ inference would silently corrupt across kinds:
    non-str dict keys (dropped), cyclic/excessively deep containers (prevents C-stack overflow),
    or str mixed with bytes-like values (`bytes`/`bytearray`/`memoryview`/`pa.Buffer`/`pa.Scalar`)
    at the same structural path at any nesting depth. Uses injective tuple paths `(str | None, ...)`
    so keys containing `.`, `[]`, or `""` never collide, and memoizes `(id, path)` so shared
    DAGs stay O(unique containers * paths) instead of exponential."""
    if depth > 256:
        raise ValueError(f"{_format_path(path)}: nesting depth exceeds 256")
    kind: str | None = None
    if isinstance(value, str):
        kind = "str"
    elif isinstance(value, (bytes, bytearray, memoryview, pa.Buffer)):
        kind = "bytes"
    elif isinstance(value, pa.Scalar):
        if not value.is_valid:
            return
        if _is_text(value.type):
            kind = "str"
        elif _is_bytes(value.type):
            kind = "bytes"
        elif isinstance(value, pa.StructScalar):
            cid = id(value)
            if cid in active:
                raise ValueError(f"{_format_path(path)}: cyclic container cannot be stored")
            key_done = (cid, path)
            if key_done in done:
                return
            keepalive[cid] = value
            active.add(cid)
            try:
                for k, v in value.items():
                    _check_text_bytes_value(v, (*path, k), seen, active, done, keepalive, depth + 1)
            finally:
                active.discard(cid)
            done.add(key_done)
            return
        elif isinstance(value, pa.ListScalar) and value.values is not None:
            if _is_text(value.values.type):
                kind = "str"
                path = (*path, None)
            elif _is_bytes(value.values.type):
                kind = "bytes"
                path = (*path, None)
            else:
                return
        else:
            return
    elif isinstance(value, dict):
        cid = id(value)
        if cid in active:
            raise ValueError(f"{_format_path(path)}: cyclic container cannot be stored")
        key_done = (cid, path)
        if key_done in done:
            return
        keepalive[cid] = value
        active.add(cid)
        try:
            for k, v in value.items():
                if not isinstance(k, str):
                    raise TypeError(
                        f"{_format_path(path)}: non-string dict key {k!r} cannot be stored in a struct"
                    )
                _check_text_bytes_value(v, (*path, k), seen, active, done, keepalive, depth + 1)
        finally:
            active.discard(cid)
        done.add(key_done)
        return
    elif isinstance(value, (list, tuple)):
        cid = id(value)
        if cid in active:
            raise ValueError(f"{_format_path(path)}: cyclic container cannot be stored")
        key_done = (cid, path)
        if key_done in done:
            return
        keepalive[cid] = value
        active.add(cid)
        elem_path = (*path, None)
        try:
            for item in value:
                _check_text_bytes_value(item, elem_path, seen, active, done, keepalive, depth + 1)
        finally:
            active.discard(cid)
        done.add(key_done)
        return
    else:
        return
    if kind is None:
        return
    prev = seen.get(path)
    if prev is not None and prev != kind:
        raise TypeError(f"{_format_path(path)}: cannot mix str and bytes values at the same path")
    seen[path] = kind


def check_dynamic_python_values(record: dict[str, object]) -> None:
    """Validate raw Python container values before dynamic Arrow inference so PyArrow cannot
    silently coerce str <-> bytes, drop non-string struct keys, or crash on cyclic containers."""
    seen: dict[tuple[str | None, ...], str] = {}
    active: set[int] = {id(record)}
    done: set[tuple[int, tuple[str | None, ...]]] = set()
    keepalive: dict[int, object] = {id(record): record}
    try:
        for key, val in record.items():
            _check_text_bytes_value(val, (key,), seen, active, done, keepalive, 1)
    except RecursionError as e:
        raise ValueError(f"container nesting too deep: {e}") from e
    finally:
        keepalive.clear()


def fit(value_type: pa.DataType, pinned_type: pa.DataType) -> pa.DataType | None:
    """The type that values of `value_type` are stored as in a column pinned to `pinned_type`;
    None when they do not fit. Usually that is `pinned_type` itself: the same type, an untyped
    one (nulls), or a scalar of the same kind (`same_kind`). Lists and structs are checked item
    by item and field by field (`_fit_struct`). A pinned field's type never changes."""
    if value_type == pinned_type or is_untyped(value_type):
        return pinned_type
    if pa.types.is_struct(value_type) and pa.types.is_struct(pinned_type):
        return _fit_struct(value_type, pinned_type)
    if is_list(value_type) and is_list(pinned_type):
        item = fit(value_type.value_type, pinned_type.value_type)
        if item is None:
            return None
        vf = pinned_type.value_field
        item_field = pa.field(vf.name, item, vf.nullable)
        return pa.large_list(item_field) if pa.types.is_large_list(pinned_type) else pa.list_(item_field)
    if pa.types.is_fixed_size_list(value_type) and pa.types.is_fixed_size_list(pinned_type):
        if value_type.list_size != pinned_type.list_size:
            return None
        item = fit(value_type.value_type, pinned_type.value_type)
        if item is None:
            return None
        vf = pinned_type.value_field
        return pa.list_(pa.field(vf.name, item, vf.nullable), pinned_type.list_size)
    if pa.types.is_map(value_type) and pa.types.is_map(pinned_type):
        if pinned_type.keys_sorted and not value_type.keys_sorted:
            return None
        if value_type.key_type != pinned_type.key_type:
            return None
        item = fit(value_type.item_type, pinned_type.item_type)
        if item is None:
            return None
        itf = pinned_type.item_field
        return pa.map_(
            pinned_type.key_field,
            pa.field(itf.name, item, itf.nullable),
            keys_sorted=pinned_type.keys_sorted,
        )
    return pinned_type if same_kind(value_type, pinned_type) else None


def _fit_struct(value_type: pa.StructType, pinned_type: pa.StructType) -> pa.StructType | None:
    """A struct value against a pinned struct. A pinned field the value lacks is stored as null.
    A field the pin also has must fit the pinned field's type. A typed field the pin lacks is
    appended to the pinned struct, in the order the fields arrive."""
    fields = list(pinned_type)
    pinned_names = [field.name for field in pinned_type]
    for field in value_type:
        if field.name in pinned_names:
            i = pinned_names.index(field.name)
            inner = fit(field.type, fields[i].type)
            if inner is None:
                return None
            fields[i] = pa.field(field.name, inner, fields[i].nullable)
        else:
            typed = without_untyped(field.type)
            if typed is not None:
                fields.append(pa.field(field.name, typed))
    return pa.struct(fields)


def cast_columns(table: pa.Table, schema: pa.Schema) -> pa.Table:
    """`table` with each column cast to its type in `schema`. The cast is safe (values that do
    not fit raise) and matches struct fields by name."""
    for i, field in enumerate(table.schema):
        target = schema.field(field.name).type
        if target != field.type:
            table = table.set_column(i, pa.field(field.name, target), table.column(i).cast(target))
    return table


def _pair_key(item: object) -> str | None:
    """Field name if `item` is a `(str, value)` pair, else None."""
    if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[0], str):
        return item[0]
    return None


def _undeclared_struct(value: object, struct_type: pa.StructType, path: str) -> list[str]:
    """Undeclared keys for any Python representation PyArrow accepts for a struct:
    a dict, a positional tuple, or a list of `(name, value)` pairs."""
    if isinstance(value, tuple) and len(value) == len(struct_type):
        return [
            k
            for f, inner in zip(struct_type, value, strict=True)
            for k in _undeclared_keys(inner, f.type, f"{path}.{f.name}")
        ]
    if isinstance(value, dict):
        fields: dict[str, pa.DataType] = {}
        for f in struct_type:
            fields.setdefault(f.name, f.type)
        found: list[str] = []
        for key, inner in value.items():
            if key in fields:
                found.extend(_undeclared_keys(inner, fields[key], f"{path}.{key}"))
            else:
                found.append(f"{path}.{key}")
        return found
    if not isinstance(value, list):
        return []
    # PyArrow reads pair-lists positionally up to len(struct_type) and ignores trailing items.
    limit = len(struct_type)
    found = []
    for idx, item in enumerate(value):
        key = _pair_key(item)
        if idx >= limit:
            found.append(f"{path}.{key}" if key is not None else f"{path}[{idx}]")
            continue
        if key is None:
            continue
        field = struct_type[idx]
        if key == field.name:
            found.extend(_undeclared_keys(item[1], field.type, f"{path}.{key}"))
        else:
            found.append(f"{path}.{key}")
    return found


def _undeclared_keys(value, declared_type: pa.DataType, path: str) -> list[str]:
    """The paths of the dict keys in `value` (at any depth, inside lists and maps too) that
    `declared_type` has no struct field for, e.g. "m.b" or "items[].z"."""
    if pa.types.is_struct(declared_type):
        return _undeclared_struct(value, declared_type, path)
    if isinstance(value, (list, tuple)) and _is_sequence(declared_type):
        return [k for item in value for k in _undeclared_keys(item, declared_type.value_type, f"{path}[]")]
    if pa.types.is_map(declared_type):
        if isinstance(value, dict):
            key_path = f"{path}[].{declared_type.key_field.name}"
            item_path = f"{path}[].{declared_type.item_field.name}"
            found: list[str] = []
            for k, v in value.items():
                found.extend(_undeclared_keys(k, declared_type.key_type, key_path))
                found.extend(_undeclared_keys(v, declared_type.item_type, item_path))
            return found
        if isinstance(value, (list, tuple)):
            entry_type = pa.struct([declared_type.key_field, declared_type.item_field])
            return [k for entry in value for k in _undeclared_keys(entry, entry_type, f"{path}[]")]
    return []


def outside_declared(record: dict, schema: pa.Schema) -> list[str]:
    """The fields of `record`, top level or nested, that the declared `schema` lacks. Arrow
    would drop an undeclared struct key without a word, losing the value."""
    found = []
    for key, value in record.items():
        if key in schema.names:
            found.extend(_undeclared_keys(value, schema.field(key).type, key))
        else:
            found.append(key)
    return sorted(set(found))
