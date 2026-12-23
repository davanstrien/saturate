"""Fixed-schema validation helpers for ParquetSink.

Pure functions over `pyarrow.Schema` and Python rows: Parquet read-back safety, temporal
materialization, non-nullable enforcement, and strict Python-to-Arrow record validation.
Nothing here does I/O or holds state.
"""

from __future__ import annotations

import numbers
import re
from typing import Any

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


def _is_sequence(arrow_type: pa.DataType) -> bool:
    """List-like Arrow types whose items live in `.value_type` / `.value_field`."""
    return (
        pa.types.is_list(arrow_type)
        or pa.types.is_large_list(arrow_type)
        or pa.types.is_fixed_size_list(arrow_type)
        or pa.types.is_list_view(arrow_type)
        or pa.types.is_large_list_view(arrow_type)
    )


def _unwrap_type(arrow_type: pa.DataType) -> pa.DataType:
    """Unwrap schema-level extension wrappers (`BaseExtensionType` -> `storage_type`),
    preserving the outer field's nullability at the call site."""
    while isinstance(arrow_type, pa.BaseExtensionType):
        arrow_type = arrow_type.storage_type
    return arrow_type


def parquet_type_issue(
    path: str,
    arrow_type: pa.DataType,
    *,
    nullable: bool = True,
    nullable_ancestor: bool = False,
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
            pa_ver=ver,
        )

    if pa.types.is_dictionary(arrow_type):
        return (
            f"{path}: explicit Arrow dictionary type {arrow_type} is not supported — "
            f"declare the underlying value type (e.g. {arrow_type.value_type}) instead; "
            "Parquet dictionary-encodes columns automatically on disk"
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
            return f"{path}: {arrow_type} has an empty struct, which parquet cannot store"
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
    except (MemoryError, pa.ArrowMemoryError, pa.ArrowCancelled):
        raise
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


def _validate_value(value: Any, dtype: pa.DataType, path: str) -> None:
    """Enforce clean Python representations and reject silent PyArrow coercions recursively."""
    if value is None or isinstance(value, pa.Scalar):
        return
    dtype = _unwrap_type(dtype)
    if (
        pa.types.is_binary(dtype)
        or pa.types.is_large_binary(dtype)
        or pa.types.is_fixed_size_binary(dtype)
        or pa.types.is_binary_view(dtype)
    ):
        if isinstance(value, str):
            raise TypeError(f"{path}: expected bytes for {dtype}, got str")
        return
    if pa.types.is_string(dtype) or pa.types.is_large_string(dtype) or pa.types.is_string_view(dtype):
        if isinstance(value, (bytes, bytearray, memoryview, pa.Buffer)):
            raise TypeError(f"{path}: expected str for {dtype}, got {type(value).__name__}")
        return
    if pa.types.is_integer(dtype):
        if isinstance(value, bool) or (
            isinstance(value, numbers.Real) and not isinstance(value, numbers.Integral)
        ):
            raise TypeError(f"{path}: expected int for {dtype}, got {type(value).__name__}")
        return
    if pa.types.is_floating(dtype) or pa.types.is_decimal(dtype):
        if isinstance(value, bool):
            raise TypeError(f"{path}: expected number for {dtype}, got bool")
        return
    if pa.types.is_struct(dtype):
        if not isinstance(value, dict):
            raise TypeError(f"{path}: expected dict for {dtype}, got {type(value).__name__}")
        fields = {field.name: field.type for field in dtype}
        extra = sorted(f"{path}.{k}" for k in value if not isinstance(k, str) or k not in fields)
        if extra:
            raise ValueError(f"fields outside the declared schema: {extra}; declare them or omit them")
        for key, inner in value.items():
            _validate_value(inner, fields[key], f"{path}.{key}")
        return
    if _is_sequence(dtype):
        if not isinstance(value, (list, tuple)):
            raise TypeError(f"{path}: expected list or tuple for {dtype}, got {type(value).__name__}")
        for item in value:
            _validate_value(item, dtype.value_type, f"{path}[]")
        return
    if pa.types.is_map(dtype):
        if not isinstance(value, dict):
            raise TypeError(f"{path}: expected dict for {dtype}, got {type(value).__name__}")
        key_path = f"{path}[].{dtype.key_field.name}"
        item_path = f"{path}[].{dtype.item_field.name}"
        for k, v in value.items():
            _validate_value(k, dtype.key_type, key_path)
            _validate_value(v, dtype.item_type, item_path)


def validate_python_record(record: dict[str, Any], schema: pa.Schema) -> None:
    """Validate `record` against `schema`: reject undeclared keys, exotic container shapes,
    and silent PyArrow `from_pylist` coercions at top level and nested depth."""
    fields = {field.name: field.type for field in schema}
    extra = sorted(str(k) for k in record if not isinstance(k, str) or k not in fields)
    if extra:
        raise ValueError(f"fields outside the declared schema: {extra}; declare them or omit them")
    for key, value in record.items():
        _validate_value(value, fields[key], key)
