"""Lightweight guards keeping public docs, CONTRACT.md tables, and signals tables aligned with code."""

from __future__ import annotations

import json
import pathlib
import re

import pytest

from saturate import Stats
from saturate.signals import (
    CAPACITY_SOURCES,
    CEILING_FLAG,
    ENGINE_SIGNATURES,
    METRICS,
    METRICS_FLAG,
    METRICS_PATH,
    REQUEST_UNITS,
)
from saturate.telemetry import Tick

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOC_FILES = [
    ROOT / "README.md",
    ROOT / "CONTRACT.md",
    *sorted((ROOT / "docs").glob("*.md")),
    ROOT / "bench" / "README.md",
]
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_INLINE_CODE_RE = re.compile(r"`[^`]*`")
_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
_SELF_REPO_LINK_RE = re.compile(r"^https://github\.com/davanstrien/saturate/(?:blob|tree)/main/(.+)$")


def _strip_code(text: str) -> str:
    out: list[str] = []
    fence_char: str | None = None
    fence_len = 0
    for line in text.splitlines():
        m = _FENCE_RE.match(line)
        if m:
            tok = m.group(1)
            if fence_char is None:
                fence_char, fence_len = tok[0], len(tok)
                continue
            if tok[0] == fence_char and len(tok) >= fence_len and line.strip() == tok:
                fence_char, fence_len = None, 0
                continue
        if fence_char is None:
            out.append(_INLINE_CODE_RE.sub("", line))
    return "\n".join(out)


def _extract_repo_targets(doc: pathlib.Path, body: str) -> list[tuple[str, pathlib.Path]]:
    targets: list[tuple[str, pathlib.Path]] = []
    for match in _LINK_RE.finditer(_strip_code(body)):
        raw = match.group(1).strip()
        if not raw:
            continue
        # Strip optional markdown link title (e.g. `path "title"`) and angle-bracket wrapper `<path>`.
        dest = raw.split(None, 1)[0].strip()
        if dest.startswith("<") and dest.endswith(">"):
            dest = dest[1:-1].strip()
        if not dest or dest.startswith(("#", "mailto:")):
            continue
        self_match = _SELF_REPO_LINK_RE.match(dest)
        if self_match is not None:
            rel = self_match.group(1).split("#", 1)[0].split("?", 1)[0].strip()
            if rel:
                targets.append((dest, (ROOT / rel).resolve()))
            continue
        if dest.startswith(("http://", "https://")):
            continue
        rel = dest.split("#", 1)[0].split("?", 1)[0].strip()
        if rel:
            targets.append((dest, (doc.parent / rel).resolve()))
    return targets


def test_markdown_links_resolve():
    """Every relative and self-repo main link in active docs resolves to an existing path."""
    broken: list[str] = []
    for doc in DOC_FILES:
        body = doc.read_text(encoding="utf-8")
        for raw, resolved in _extract_repo_targets(doc, body):
            if not resolved.exists():
                broken.append(f"{doc.relative_to(ROOT)} -> {raw}")
    assert not broken, f"broken markdown links: {broken}"


def test_markdown_link_extractor_ignores_inline_code_and_handles_angle_brackets():
    doc = ROOT / "docs" / "design.md"
    sample = (
        "Inline `[not-a-link](missing.md)` is ignored.\n"
        'Angle link [guide](<guide.md#top>) and title [dev](dev.md "title") resolve.\n'
        "Self-repo [decisions](https://github.com/davanstrien/saturate/blob/main/docs/decisions.md).\n"
    )
    extracted = _extract_repo_targets(doc, sample)
    assert [p for _, p in extracted] == [
        (ROOT / "docs" / "guide.md").resolve(),
        (ROOT / "docs" / "dev.md").resolve(),
        (ROOT / "docs" / "decisions.md").resolve(),
    ]


@pytest.mark.internals
def test_contract_telemetry_and_stats_keys_match_code():
    """CONTRACT.md §6 telemetry table and §7 Stats key list match Tick and Stats.to_json()."""
    contract = (ROOT / "CONTRACT.md").read_text(encoding="utf-8")

    # §6 Telemetry table: key column may group related keys with `/` (e.g. `waiting` / `running`).
    s6_match = re.search(r"^## 6\. Telemetry\b(.*?)(?=^## 7\.)", contract, re.S | re.M)
    assert s6_match is not None, "CONTRACT.md §6 Telemetry section not found"
    telemetry_keys: set[str] = set()
    for line in s6_match.group(1).splitlines():
        if not line.startswith("|"):
            continue
        first_cell = line.split("|", 2)[1].strip()
        if not first_cell or first_cell == "key" or set(first_cell) <= {"-", ":"}:
            continue
        telemetry_keys.update(re.findall(r"`([a-z0-9_]+)`", first_cell))
    assert telemetry_keys == set(Tick.__annotations__)

    # §7 Stats keys prose list: take backticked identifiers outside parenthetical explanations.
    s7_match = re.search(r"^`Stats` keys[^:\n]*:\s*(.*?)(?:\n\n|\Z)", contract, re.S | re.M)
    assert s7_match is not None, "CONTRACT.md §7 Stats keys list not found"
    stats_text = s7_match.group(1)
    outside_parens: list[str] = []
    depth = 0
    for ch in stats_text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif depth == 0:
            outside_parens.append(ch)
    stats_keys = set(re.findall(r"`([a-z0-9_]+)`", "".join(outside_parens)))
    assert stats_keys == set(json.loads(Stats().to_json()))


@pytest.mark.internals
def test_signals_tables_are_consistent():
    """Every engine and probe path across signals.py tables is declared consistently."""
    metric_engines = {m.engine for m in METRICS}
    assert metric_engines == set(CEILING_FLAG) == set(METRICS_FLAG)
    assert set(METRICS_PATH) <= metric_engines
    capacity_paths = {path for path, _, _, _ in CAPACITY_SOURCES}
    assert {engine for _, _, engine, _ in CAPACITY_SOURCES} <= metric_engines
    assert {engine for _, _, engine in ENGINE_SIGNATURES} <= metric_engines
    assert {path for path, _, _ in ENGINE_SIGNATURES} <= capacity_paths
    assert set(REQUEST_UNITS) <= metric_engines
    for engine, template in CEILING_FLAG.items():
        formatted = template.format(n=16)
        assert "16" in formatted, f"CEILING_FLAG[{engine!r}] did not format {{n}}: {formatted!r}"
