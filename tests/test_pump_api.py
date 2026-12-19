"""pump() is the front door: its docstring must document every parameter and the
shard= contract (selects input, with an escape hatch)."""

import dataclasses
import inspect
import typing

import pytest

import saturate
from saturate import pump, stream


def test_pump_docstring_covers_every_parameter():
    doc = pump.__doc__
    assert doc is not None and doc != ""
    for name in inspect.signature(pump).parameters:
        assert f"{name}:" in doc, name


def test_pump_docstring_says_shard_selects_input():
    doc = pump.__doc__
    assert doc is not None
    assert "processes only" in doc and "shard_of" in doc
    assert "split by `shard_of`" in doc


def test_all_public_exports_have_docstrings():
    missing = []
    for name in saturate.__all__:
        obj = getattr(saturate, name)
        if callable(obj) or inspect.isclass(obj):
            doc = (getattr(obj, "__doc__", None) or "").strip()
            if not doc or (dataclasses.is_dataclass(obj) and doc.startswith(f"{name}(")):
                missing.append(name)
    assert not missing, f"missing docstrings on public exports: {missing}"


def test_stream_rejects_non_dict_tuple_payload():
    """(id, payload) tuples must carry a dict payload, never silently yield non-dicts."""
    with pytest.raises(TypeError, match="must be dict"):
        list(stream([(1, 1)]))  # ty: ignore[invalid-argument-type]


def test_sink_lazy_drain_and_unknown_export():
    """saturate.sink still exposes lazy drain() at runtime and rejects unknown names."""
    import saturate.sink

    assert saturate.sink.drain is saturate.drain
    missing_attr = "not_a_real_export"
    with pytest.raises(AttributeError):
        getattr(saturate.sink, missing_attr)


def test_pump_type_hints_resolve_at_runtime():
    """Public pump() annotations must resolve via typing.get_type_hints() without NameError."""
    hints = typing.get_type_hints(pump)
    assert "timeouts" in hints and "rows" in hints
