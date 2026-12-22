"""bucket_rows: glob discovery, path ids, skip- and shard-before-read, prefetch.

All on local tmp dirs (fsspec local filesystem) — no network.
"""

import pytest

from saturate import bucket_rows


def make_tree(tmp_path):
    (tmp_path / "scans" / "vol1").mkdir(parents=True)
    (tmp_path / "scans" / "vol2").mkdir(parents=True)
    (tmp_path / "scans" / "vol1" / "p1.png").write_bytes(b"one")
    (tmp_path / "scans" / "vol1" / "p2.png").write_bytes(b"two")
    (tmp_path / "scans" / "vol2" / "p3.png").write_bytes(b"three")
    (tmp_path / "scans" / "notes.txt").write_bytes(b"not an image")
    return tmp_path / "scans"


def test_root_relative_ids_and_bytes(tmp_path):
    root = make_tree(tmp_path)
    rows = list(bucket_rows(f"{root}/**/*.png", root=str(root)))
    assert [rid for rid, _ in rows] == ["vol1/p1.png", "vol1/p2.png", "vol2/p3.png"]
    assert rows[0][1]["bytes"] == b"one"
    assert rows[0][1]["path"].endswith("vol1/p1.png")


def test_glob_excludes_non_matching_and_dirs(tmp_path):
    root = make_tree(tmp_path)
    rows = list(bucket_rows(f"{root}/*", root=str(root)))
    # notes.txt matches; the vol1/vol2 DIRECTORIES must not become rows
    assert [rid for rid, _ in rows] == ["notes.txt"]


def test_skip_filters_before_read(tmp_path):
    root = make_tree(tmp_path)
    rows = list(bucket_rows(f"{root}/**/*.png", root=str(root), skip={"vol1/p1.png", "vol2/p3.png"}))
    assert [rid for rid, _ in rows] == ["vol1/p2.png"]


def test_read_false_lists_only(tmp_path):
    root = make_tree(tmp_path)
    rows = list(bucket_rows(f"{root}/**/*.png", read=False))
    assert all("bytes" not in row for _, row in rows)
    assert len(rows) == 3


def test_prefetch_preserves_order(tmp_path):
    root = tmp_path / "many"
    root.mkdir()
    for i in range(37):
        (root / f"f{i:03d}.bin").write_bytes(bytes([i]))
    rows = list(bucket_rows(f"{root}/*.bin", root=str(root), prefetch=5))
    assert [rid for rid, _ in rows] == [f"f{i:03d}.bin" for i in range(37)]
    assert all(row["bytes"] == bytes([i]) for i, (_, row) in enumerate(rows))


def test_callable_ids(tmp_path):
    root = make_tree(tmp_path)
    rows = list(bucket_rows(f"{root}/**/*.png", ids=lambda p: p.rsplit("/", 1)[-1]))
    assert [rid for rid, _ in rows] == ["p1.png", "p2.png", "p3.png"]


def test_callable_ids_none_or_empty_raises(tmp_path):
    """Returning None or "" from ids= raises instead of colliding every row on "None"."""
    root = make_tree(tmp_path)
    with pytest.raises(ValueError, match="produced no id"):
        list(bucket_rows(f"{root}/**/*.png", ids=lambda p: None, read=False))
    with pytest.raises(ValueError, match="produced no id"):
        list(bucket_rows(f"{root}/**/*.png", ids=lambda p: "", read=False))
    assert ids_of(f"{root}/vol1/p1.png", ids=lambda p: 0) == ["0"]  # 0 is a valid id


def test_empty_glob_yields_nothing(tmp_path):
    (tmp_path / "empty").mkdir()
    assert list(bucket_rows(f"{tmp_path}/empty/*.png")) == []


def test_limit_zero_and_negative_select_nothing(tmp_path):
    root = make_tree(tmp_path)
    assert list(bucket_rows(f"{root}/**/*.png", limit=0)) == []
    assert list(bucket_rows(f"{root}/**/*.png", limit=-3)) == []


def test_unsupported_ids_string_raises(tmp_path):
    root = make_tree(tmp_path)
    with pytest.raises(ValueError, match="path.*or a callable"):
        list(bucket_rows(f"{root}/**/*.png", ids="content"))  # ty: ignore[invalid-argument-type]


def test_bracket_glob_gets_root_relative_ids(tmp_path):
    root = make_tree(tmp_path)
    rows = list(bucket_rows(f"{root}/[vw]*/*.png", root=str(root), read=False))
    # a bracket glob matches like any other; ids are relative to root
    assert [rid for rid, _ in rows] == ["vol1/p1.png", "vol1/p2.png", "vol2/p3.png"]


def test_literal_brace_dirname_is_not_magic(tmp_path):
    d = tmp_path / "scan{raw}"
    d.mkdir()
    (d / "page.png").write_bytes(b"pg")
    rows = list(bucket_rows(f"{d}/*.png", root=str(d)))
    # fsspec doesn't brace-expand: { is a literal part of the root
    assert [rid for rid, _ in rows] == ["page.png"]


def test_chained_uri_zip(tmp_path):
    import zipfile

    zp = tmp_path / "arch.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("a.txt", "alpha")
        z.writestr("sub/b.txt", "beta")
    rows = list(bucket_rows(f"zip://**/*.txt::{zp}"))
    assert sorted(rid for rid, _ in rows) == ["a.txt", "sub/b.txt"]
    assert dict(rows)["a.txt"]["bytes"] == b"alpha"


def make_volumes(tmp_path):
    """Two volumes whose files share names: the case that collided."""
    for vol in ("vol1", "vol2"):
        (tmp_path / "scans" / vol).mkdir(parents=True)
        for page in ("p1.png", "p2.png"):
            (tmp_path / "scans" / vol / page).write_bytes(f"{vol}/{page}".encode())
    return tmp_path / "scans"


def ids_of(pattern, **kw):
    return [rid for rid, _ in bucket_rows(pattern, read=False, **kw)]


def test_sibling_globs_do_not_collide(tmp_path):
    """vol1/*.png and vol2/*.png both yielded p1.png, p2.png: writing vol2 into the output
    that holds vol1 processed nothing (#34)."""
    scans = make_volumes(tmp_path)
    assert not set(ids_of(f"{scans}/vol1/*.png")) & set(ids_of(f"{scans}/vol2/*.png"))
    vol1 = ids_of(f"{scans}/vol1/*.png", root=str(scans))
    vol2 = ids_of(f"{scans}/vol2/*.png", root=str(scans))
    assert not set(vol1) & set(vol2)


def test_widening_the_glob_keeps_ids(tmp_path):
    """Widening vol1/*.png to **/*.png renamed every id, so a resume redid everything (#34)."""
    scans = make_volumes(tmp_path)
    assert set(ids_of(f"{scans}/vol1/*.png")) < set(ids_of(f"{scans}/**/*.png"))
    assert ids_of(f"{scans}/vol1/*.png", root=str(scans)) == ["vol1/p1.png", "vol1/p2.png"]


def test_a_path_outside_root_raises(tmp_path):
    scans = make_volumes(tmp_path)
    with pytest.raises(ValueError, match="not under root"):
        ids_of(f"{scans}/**/*.png", root=str(scans / "vol1"))


def test_shard_selects_before_reading(tmp_path, monkeypatch):
    """Fan-out fetched every object on every shard (#34): only this shard's objects are read."""
    from fsspec.implementations.local import LocalFileSystem

    from saturate import shard_of

    root = tmp_path / "many"
    root.mkdir()
    for i in range(40):
        (root / f"f{i:03d}.bin").write_bytes(bytes([i]))
    opened = []
    real_open = LocalFileSystem._open

    def counting_open(self, path, *a, **kw):
        opened.append(path)
        return real_open(self, path, *a, **kw)

    monkeypatch.setattr(LocalFileSystem, "_open", counting_open)
    slices = [list(bucket_rows(f"{root}/*.bin", root=str(root), shard=(r, 4))) for r in range(4)]
    assert sorted(rid for s in slices for rid, _ in s) == [f"f{i:03d}.bin" for i in range(40)]
    for rank, s in enumerate(slices):
        assert all(shard_of(rid, 4) == rank for rid, _ in s)
    assert len(opened) == 40  # each object fetched once, by its own shard


def test_limit_counts_the_input_before_shard_and_skip(tmp_path):
    """limit means the first N objects of the listing, as in dataset_rows: K shards with one
    limit cover those N objects between them, and a resume with the same limit finishes the
    same N (it does not take N new ones)."""
    root = tmp_path / "many"
    root.mkdir()
    for i in range(40):
        (root / f"f{i:03d}.bin").write_bytes(bytes([i]))
    first_ten = [f"f{i:03d}.bin" for i in range(10)]
    slices = [ids_of(f"{root}/*.bin", root=str(root), limit=10, shard=(r, 4)) for r in range(4)]
    assert sorted(rid for s in slices for rid in s) == first_ten
    rest = ids_of(f"{root}/*.bin", root=str(root), limit=10, skip=set(first_ten[:7]))
    assert rest == first_ten[7:]


def test_default_ids_are_the_listed_paths(tmp_path):
    """Without root=, an id is the path fsspec lists (here the absolute local path), so no
    store layout is guessed."""
    scans = make_volumes(tmp_path)
    assert ids_of(f"{scans}/vol1/*.png") == [f"{scans}/vol1/p1.png", f"{scans}/vol1/p2.png"]


def test_a_root_on_another_filesystem_raises_before_listing(tmp_path):
    """A root on another filesystem raises before listing. root="buckets/org/b" for an hf://
    pattern would resolve to a local path, every match would be "not under root", and an empty
    glob would say nothing."""
    with pytest.raises(ValueError, match="same filesystem"):
        bucket_rows(f"{tmp_path}/*.png", root="memory://scans")


def test_root_with_callable_ids_enforces_containment_and_passes_relative_path(tmp_path):
    """Combining root= with a callable ids= enforces true containment under root (including
    local .. traversal, symlink escapes, distinct in-root symlinks, POSIX root='/', Windows
    ntpath normalization, and chained zip archive roots) and passes the root-relative path."""
    import ntpath
    import zipfile

    from saturate.sources import _local_rel_under_root

    scans = make_volumes(tmp_path)
    seen: list[str] = []

    def make_id(rel: str) -> str:
        seen.append(rel)
        return f"id:{rel}"

    got = ids_of(f"{scans}/**/*.png", root=str(scans), ids=make_id)
    assert seen == ["vol1/p1.png", "vol1/p2.png", "vol2/p1.png", "vol2/p2.png"]
    assert got == [f"id:{p}" for p in seen]

    with pytest.raises(ValueError, match="not under root"):
        ids_of(f"{scans}/**/*.png", root=str(scans / "vol1"), ids=make_id)

    # Distinct in-root symlink preserves its own listed root-relative ID (not collapsed to target).
    (scans / "vol1" / "alias.png").symlink_to(scans / "vol1" / "p1.png")
    got_with_inroot_link = ids_of(f"{scans}/vol1/*.png", root=str(scans), ids=lambda rel: rel)
    assert got_with_inroot_link == ["vol1/alias.png", "vol1/p1.png", "vol1/p2.png"]

    # Local `..` lexical escape must be rejected.
    with pytest.raises(ValueError, match="not under root"):
        ids_of(f"{scans}/vol1/../vol2/*.png", root=str(scans / "vol1"), ids=make_id)

    # Local symlink escaping root must be rejected.
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"secret")
    (scans / "vol1" / "escape.png").symlink_to(outside)
    with pytest.raises(ValueError, match="not under root"):
        ids_of(f"{scans}/vol1/*.png", root=str(scans / "vol1"), ids=make_id)

    # POSIX filesystem root "/" yields relative IDs with no leading slash.
    root_slash_ids = ids_of(f"{scans}/vol2/*.png", root="/", ids=lambda rel: rel)
    assert root_slash_ids and all(not rid.startswith("/") for rid in root_slash_ids)

    # Windows ntpath semantics (tested deterministically on POSIX CI): forward-slash relative IDs,
    # backslash normalization, and cross-drive rejection.
    class _FakeNtPath:
        sep = "\\"
        commonpath = staticmethod(ntpath.commonpath)
        relpath = staticmethod(ntpath.relpath)
        abspath = staticmethod(ntpath.normpath)
        realpath = staticmethod(ntpath.normpath)

    assert (
        _local_rel_under_root(
            "C:/tmp/scans/vol1/p1.png",
            "C:\\tmp\\scans",
            "C:\\tmp\\scans",
            pathmod=_FakeNtPath,
        )
        == "vol1/p1.png"
    )
    with pytest.raises(ValueError, match="not under root"):
        _local_rel_under_root(
            "D:/tmp/scans/vol1/p1.png",
            "C:\\tmp\\scans",
            "C:\\tmp\\scans",
            pathmod=_FakeNtPath,
        )

    # Chained zip archive with empty root accepts archive-relative paths, and rejects a different zip.
    z1 = tmp_path / "a1.zip"
    z2 = tmp_path / "a2.zip"
    with zipfile.ZipFile(z1, "w") as z:
        z.writestr("a.txt", "alpha")
    with zipfile.ZipFile(z2, "w") as z:
        z.writestr("b.txt", "beta")
    assert ids_of(f"zip://**/*.txt::{z1}", root=f"zip://::{z1}", ids=lambda rel: f"z:{rel}") == ["z:a.txt"]
    with pytest.raises(ValueError, match="same filesystem"):
        ids_of(f"zip://**/*.txt::{z1}", root=f"zip://::{z2}", ids=lambda rel: f"z:{rel}")
