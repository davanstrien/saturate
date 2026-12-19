"""pump() is the front door: its docstring must document every parameter and the
shard= contract (selects input, with an escape hatch)."""

import dataclasses
import inspect

import saturate
from saturate import pump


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
