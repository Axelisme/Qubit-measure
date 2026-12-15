"""Exercise classification with real local metadata and plain Drive listings."""

import hashlib
import os
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Literal

import pytest
from zcu_tools.utils.data_sync.drive import CloudItem, CloudListing, SkippedCloudItem
from zcu_tools.utils.data_sync.local import scan_local
from zcu_tools.utils.data_sync.plan import plan_sync
from zcu_tools.utils.data_sync.state import StateEntry, StateStore

_MTIME = 1_721_123_456_789
_ROOT = "scope"


def _write(root: Path, path: str, content: bytes, mtime: int = _MTIME) -> None:
    file = root / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(content)
    os.utime(file, ns=(0, mtime * 1_000_000))


def _file(
    name: str,
    content: bytes,
    *,
    item_id: str | None = None,
    parent: str = _ROOT,
    mtime: int = _MTIME,
) -> CloudItem:
    return CloudItem(
        item_id or name,
        name,
        parent,
        False,
        len(content),
        hashlib.md5(content, usedforsecurity=False).hexdigest(),
        mtime,
    )


def _folder(
    name: str,
    *,
    item_id: str = "folder",
    parent: str = _ROOT,
) -> CloudItem:
    return CloudItem(item_id, name, parent, True, None, None, None)


def _baseline(root: Path, *items: CloudItem) -> dict[str, StateEntry]:
    return {row.path: row for row in _plan(root, *items).state.upsert}


def _plan(
    root: Path,
    *items: CloudItem,
    baseline: Mapping[str, StateEntry] | None = None,
    prefix: str | None = None,
):
    return plan_sync(
        prefix,
        scan_local(root, prefix),
        _ROOT,
        CloudListing(items, ()),
        baseline or {},
        case_sensitive=True,
    )


def test_first_adoption_matches_content_and_only_copies_one_sided_items(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "matched", b"same")
    _write(tmp_path, "different", b"first")
    _write(tmp_path, "upload", b"local")

    plan = _plan(
        tmp_path,
        _file("matched", b"same"),
        _file("different", b"other", mtime=_MTIME + 1),
        _file("download", b"cloud"),
    )

    assert {(a.kind, a.target, a.path) for a in plan.actions} == {
        ("copy", "local", "download"),
        ("copy", "cloud", "upload"),
    }
    assert [(row.path, row.cloud_id) for row in plan.state.upsert] == [
        ("matched", "matched")
    ]
    assert [conflict.path for conflict in plan.conflicts] == ["different"]
    assert not plan.state.remove


@pytest.mark.parametrize("target", ["cloud", "local"])
def test_directory_relocation_collapses_descendants_but_keeps_edits_and_child_moves(
    tmp_path: Path,
    target: str,
) -> None:
    _write(tmp_path, "old/untouched", b"unchanged")
    _write(tmp_path, "old/edited", b"old")
    _write(tmp_path, "old/before", b"child")
    _write(tmp_path, "destination/existing", b"shared")
    parent = _folder("destination", item_id="destination-id")
    existing = _file("existing", b"shared", parent=parent.id)
    old = _folder("old")
    unchanged = _file("untouched", b"unchanged", parent=old.id)
    edited = _file("edited", b"old", parent=old.id)
    child = _file("before", b"child", parent=old.id, item_id="child-id")
    baseline = _baseline(tmp_path, edited, parent, old, child, unchanged, existing)
    if target == "cloud":
        (tmp_path / "old").rename(tmp_path / "destination/new")
        _write(tmp_path, "destination/new/edited", b"changed")
        (tmp_path / "destination/new/before").rename(tmp_path / "destination/new/after")
        items = (edited, parent, old, child, unchanged, existing)
    else:
        items = (
            _file("edited", b"changed", parent=old.id),
            parent,
            _folder("new", parent=parent.id),
            _file("after", b"child", parent=old.id, item_id="child-id"),
            unchanged,
            existing,
        )

    plan = _plan(tmp_path, *items, baseline=baseline)

    assert not plan.conflicts
    assert {(a.kind, a.target, a.previous_path, a.path) for a in plan.actions} == {
        ("move", target, "old", "destination/new"),
        ("move", target, "old/before", "destination/new/after"),
        ("copy", target, None, "destination/new/edited"),
    }
    if target == "cloud":
        assert {a.cloud_item for a in plan.actions if a.kind == "move"} == {old, child}


@pytest.mark.parametrize(
    ("local_change", "cloud_change", "local_reason", "cloud_reason"),
    [
        ("edit", "edit", "modified", "modified"),
        ("delete", "edit", "deleted", "modified"),
        ("rename", "rename", "local-name", "cloud-name"),
    ],
)
def test_conflicting_file_results_preserve_both_sides_and_old_state(
    tmp_path: Path,
    local_change: str,
    cloud_change: str,
    local_reason: str,
    cloud_reason: str,
) -> None:
    _write(tmp_path, "file", b"base")
    old = _file("file", b"base", item_id="id")
    baseline = _baseline(tmp_path, old)
    if local_change == "edit":
        _write(tmp_path, "file", b"left", _MTIME + 1)
    elif local_change == "delete":
        (tmp_path / "file").unlink()
    else:
        (tmp_path / "file").rename(tmp_path / "local-name")
    remote = (
        _file("file", b"else", item_id=old.id, mtime=_MTIME + 1)
        if cloud_change == "edit"
        else _file("cloud-name", b"base", item_id=old.id)
    )

    plan = _plan(tmp_path, remote, baseline=baseline)

    assert not plan.actions
    assert not plan.state.upsert and not plan.state.remove
    [conflict] = plan.conflicts
    assert conflict.path == "file"
    assert local_reason in conflict.local
    assert cloud_reason in conflict.cloud


@pytest.mark.parametrize(
    ("local_change", "cloud_change"),
    [("rename", "add"), ("rename", "edit"), ("delete", "add")],
)
def test_directory_conflict_keeps_the_whole_subtree_frozen(
    tmp_path: Path,
    local_change: str,
    cloud_change: str,
) -> None:
    _write(tmp_path, "run/file", b"old")
    folder = _folder("run")
    original = _file("file", b"old", parent=folder.id)
    baseline = _baseline(tmp_path, folder, original)
    if local_change == "rename":
        (tmp_path / "run").rename(tmp_path / "new")
        _write(tmp_path, "new/left-only", b"also excluded from this plan")
    else:
        (tmp_path / "run/file").unlink()
        (tmp_path / "run").rmdir()
    cloud_items = (
        (folder, original, _file("added", b"added", parent=folder.id))
        if cloud_change == "add"
        else (folder, _file("file", b"edited", parent=folder.id))
    )
    _write(tmp_path, "outside", b"independent")

    plan = _plan(tmp_path, *cloud_items, baseline=baseline)

    assert {(a.kind, a.target, a.path) for a in plan.actions} == {
        ("copy", "cloud", "outside"),
    }
    assert not plan.state.upsert and not plan.state.remove
    [conflict] = plan.conflicts
    assert conflict.path == "run"
    assert ("new" if local_change == "rename" else "deleted") in conflict.local
    assert ("added" if cloud_change == "add" else "modified") in conflict.cloud


@pytest.mark.parametrize("deleted", ["file", "directory", "conflicted-directory"])
def test_unrelated_new_file_is_uploaded_even_if_it_reuses_an_inode(
    tmp_path: Path,
    deleted: Literal["file", "directory", "conflicted-directory"],
) -> None:
    old_path = "a.h5" if deleted == "file" else "run/a.h5"
    _write(tmp_path, old_path, b"old")
    folder = _folder("run")
    old_file = _file("a.h5", b"old", parent=_ROOT if deleted == "file" else folder.id)
    cloud = (old_file,) if deleted == "file" else (folder, old_file)
    baseline = _baseline(tmp_path, *cloud)
    if deleted == "conflicted-directory":
        cloud += (_file("cloud-only.h5", b"new", parent=folder.id),)

    # Allocate the new file while the old entries still exist for a distinct inode.
    _write(tmp_path, "b.h5", b"unrelated", _MTIME + 1)
    (tmp_path / old_path).unlink()
    if deleted != "file":
        (tmp_path / "run").rmdir()
    fresh_scan = scan_local(tmp_path, None)
    reused_from = "run" if deleted == "directory" else old_path
    reused_scan = replace(
        fresh_scan,
        items={
            "b.h5": replace(fresh_scan.items["b.h5"], inode=baseline[reused_from].inode)
        },
    )
    listing = CloudListing(cloud, ())

    fresh = plan_sync(None, fresh_scan, _ROOT, listing, baseline, case_sensitive=True)
    reused = plan_sync(None, reused_scan, _ROOT, listing, baseline, case_sensitive=True)

    expected = {("copy", "cloud", "b.h5")}
    if deleted != "conflicted-directory":
        expected.update(("delete", "cloud", path) for path in baseline)
    assert {(a.kind, a.target, a.path) for a in fresh.actions} == expected
    assert [c.path for c in fresh.conflicts] == (
        ["run"] if deleted == "conflicted-directory" else []
    )
    assert reused == fresh


@pytest.mark.parametrize("content", [b"base", b"edit"], ids=["touch", "edit"])
def test_file_rename_with_same_size_and_new_mtime(
    tmp_path: Path, content: bytes
) -> None:
    _write(tmp_path, "a.h5", b"base")
    original = _file("a.h5", b"base")
    baseline = _baseline(tmp_path, original)
    (tmp_path / "a.h5").rename(tmp_path / "b.h5")
    _write(tmp_path, "b.h5", content, _MTIME + 10)

    plan = _plan(tmp_path, original, baseline=baseline)

    assert not plan.conflicts
    if content == b"base":
        assert {(a.kind, a.target, a.previous_path, a.path) for a in plan.actions} == {
            ("move", "cloud", "a.h5", "b.h5"),
            ("mtime", "local", None, "b.h5"),
        }
    else:
        assert {(a.kind, a.target, a.previous_path, a.path) for a in plan.actions} == {
            ("copy", "cloud", None, "b.h5"),
            ("delete", "cloud", None, "a.h5"),
        }


def test_replan_after_interrupt_records_completed_move_and_copy_only_once(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "old/complete", b"base")
    _write(tmp_path, "old/pending", b"base")
    old = _folder("old")
    complete = _file("complete", b"base", parent=old.id)
    pending = _file("pending", b"base", parent=old.id)
    baseline = _baseline(tmp_path, old, complete, pending)
    (tmp_path / "old").rename(tmp_path / "new")
    _write(tmp_path, "new/complete", b"synced", _MTIME + 2)
    _write(tmp_path, "new/pending", b"still pending", _MTIME + 2)
    new = _folder("new")
    uploaded = _file(
        "complete",
        b"synced",
        item_id="replacement-id",
        parent=new.id,
        mtime=_MTIME + 2,
    )

    plan = _plan(tmp_path, new, uploaded, pending, baseline=baseline)

    assert not plan.conflicts
    assert {(a.kind, a.target, a.path) for a in plan.actions} == {
        ("copy", "cloud", "new/pending"),
    }
    assert {(r.path, r.cloud_id) for r in plan.state.upsert} == {
        ("new", old.id),
        ("new/complete", uploaded.id),
    }
    assert set(plan.state.remove) == {"old", "old/complete"}


def test_partial_directory_deletion_does_not_conflict_with_already_deleted_file(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "run/removed", b"base")
    _write(tmp_path, "run/remaining", b"base")
    folder = _folder("run")
    gone = _file("removed", b"base", parent=folder.id)
    remaining = _file("remaining", b"base", parent=folder.id)
    baseline = _baseline(tmp_path, folder, gone, remaining)
    for child in ("run/removed", "run/remaining"):
        (tmp_path / child).unlink()
    (tmp_path / "run").rmdir()

    plan = _plan(tmp_path, folder, remaining, baseline=baseline)

    assert not plan.conflicts
    assert {a.path for a in plan.actions if a.kind == "delete"} == {
        "run",
        "run/remaining",
    }
    assert plan.state.remove == ("run/removed",)


@pytest.mark.parametrize("changed_side", ["local", "cloud", "adoption"])
def test_same_size_touches_compare_md5_and_align_mtime_without_copying(
    tmp_path: Path,
    changed_side: str,
) -> None:
    _write(tmp_path, "file", b"data")
    original = _file("file", b"data")
    baseline = _baseline(tmp_path, original) if changed_side != "adoption" else {}
    current = original
    if changed_side == "cloud":
        current = _file("file", b"data", mtime=_MTIME + 10)
    else:
        _write(tmp_path, "file", b"data", _MTIME + 10)

    plan = _plan(tmp_path, current, baseline=baseline)

    assert not plan.conflicts
    assert [(a.kind, a.target, a.path, a.mtime_ms) for a in plan.actions] == [
        ("mtime", "local", "file", current.mtime_ms),
    ]
    os.utime(tmp_path / "file", ns=(0, (current.mtime_ms or 0) * 1_000_000))
    replanned = _plan(tmp_path, current, baseline=baseline)
    assert not replanned.actions
    assert not replanned.conflicts
    assert (not baseline or current != original) == bool(replanned.state.upsert)


def test_child_scope_written_first_leaves_parent_plan_only_outside_child(
    tmp_path: Path,
) -> None:
    data = tmp_path / "labdata"
    _write(data, "op/file", b"file")
    _write(data, "op-old/file", b"other")
    cloud_file = _file("file", b"file", item_id="synced-id")
    store = StateStore(tmp_path / "cache", data, "full-root")

    scoped = _plan(data, cloud_file, prefix="op", baseline=store.read("op"))
    store.update("op", scoped.state)
    assert not scoped.actions
    parent = _folder("op", item_id=_ROOT, parent="full-root")
    plan = plan_sync(
        None,
        scan_local(data, None),
        "full-root",
        CloudListing(
            (
                parent,
                _file("file", b"file", item_id="synced-id"),
            ),
            (),
        ),
        store.read(None),
        case_sensitive=True,
    )

    assert {(a.kind, a.target, a.path) for a in plan.actions} == {
        ("mkdir", "cloud", "op-old"),
        ("copy", "cloud", "op-old/file"),
    }
    assert {row.path for row in plan.state.upsert} == {"op"}


def test_skipped_names_never_shadow_safe_paths_or_adopt_ambiguous_subtrees(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "same/child", b"keep")
    _write(tmp_path, "case", b"local")
    _write(tmp_path, "safe/nested", b"local")
    left = _folder("same", item_id="left")
    right = _folder("same", item_id="right")
    listing = CloudListing(
        (
            _file("child", b"keep", parent=left.id),
            left,
            right,
            _file("Case", b"cloud"),
            _file("has／slash", b"translated"),
            _file("has\nnewline", b"translated"),
            _file("safe/nested", b"raw cloud name, not a subtree"),
            _file(".DATA-SYNC", b"protected"),
        ),
        (SkippedCloudItem("shortcut-id", "shortcut", _ROOT, "shortcut"),),
    )

    plan = plan_sync(
        None, scan_local(tmp_path, None), _ROOT, listing, {}, case_sensitive=False
    )

    assert {s.path for s in plan.skipped} == {
        "same",
        "case",
        "Case",
        "has／slash",
        "has\nnewline",
        "safe/nested",
        "shortcut",
    }
    assert not plan.conflicts
    assert {(a.kind, a.target, a.path) for a in plan.actions} == {
        ("mkdir", "cloud", "safe"),
        ("copy", "cloud", "safe/nested"),
    }
    assert not plan.state.upsert and not plan.state.remove


def test_cloud_item_moved_into_ambiguity_does_not_delete_its_local_counterpart(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "last-good", b"base")
    original = _file("last-good", b"base", item_id="tracked")
    baseline = _baseline(tmp_path, original)
    duplicate = _file("duplicate", b"base", item_id=original.id)

    plan = _plan(tmp_path, duplicate, _file("duplicate", b"another"), baseline=baseline)

    assert [item.path for item in plan.skipped] == ["duplicate"]
    assert not plan.actions and not plan.conflicts
    assert not plan.state.upsert and not plan.state.remove


@pytest.mark.parametrize("moving_occupant", [False, True])
def test_move_into_occupied_path_never_overwrites_the_target(
    tmp_path: Path,
    moving_occupant: bool,
) -> None:
    _write(tmp_path, "old", b"move")
    _write(tmp_path, "target", b"occupant")
    primary = _file("old", b"move", item_id="primary")
    occupant = _file("target", b"occupant", item_id="occupant")
    baseline = _baseline(tmp_path, primary, occupant)
    renamed = _file("target", b"move", item_id=primary.id)
    items = [renamed]
    if moving_occupant:
        items.append(_file("third", b"occupant", item_id=occupant.id))

    plan = _plan(tmp_path, *items, baseline=baseline)

    assert not plan.actions
    assert not plan.state.upsert and not plan.state.remove
    assert any(c.path == "old" and "occupied" in c.local for c in plan.conflicts)


@pytest.mark.parametrize("replaced_side", ["local", "cloud"])
def test_completed_file_move_and_copy_converge_even_when_copy_replaced_identity(
    tmp_path: Path,
    replaced_side: str,
) -> None:
    _write(tmp_path, "old", b"base")
    original = _file("old", b"base", item_id="original")
    baseline = _baseline(tmp_path, original)
    if replaced_side == "local":
        _write(tmp_path, "temporary", b"new bytes", _MTIME + 2)
        (tmp_path / "old").unlink()
        (tmp_path / "temporary").rename(tmp_path / "renamed")
    else:
        (tmp_path / "old").rename(tmp_path / "renamed")
        _write(tmp_path, "renamed", b"new bytes", _MTIME + 2)
    cloud_id = "replacement" if replaced_side == "cloud" else original.id
    current = _file("renamed", b"new bytes", item_id=cloud_id, mtime=_MTIME + 2)

    plan = _plan(tmp_path, current, baseline=baseline)

    assert not plan.actions and not plan.conflicts
    [row] = plan.state.upsert
    assert (row.path, row.cloud_id) == ("renamed", cloud_id)
    assert row.inode == scan_local(tmp_path, None).items["renamed"].inode
    assert plan.state.remove == ("old",)


def test_plan_refuses_to_hash_file_replaced_with_a_link_after_scan(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "file", b"data")
    local = scan_local(tmp_path, None)
    _write(tmp_path, "other", b"data")
    (tmp_path / "file").unlink()
    (tmp_path / "file").symlink_to(tmp_path / "other")
    remote = _file("file", b"data", mtime=_MTIME + 1)

    with pytest.raises(OSError, match="Cannot hash a link"):
        plan_sync(
            None, local, _ROOT, CloudListing((remote,), ()), {}, case_sensitive=True
        )


def test_scoped_plan_rejects_supplied_items_outside_path(tmp_path: Path) -> None:
    _write(tmp_path, "outside", b"keep")
    local = scan_local(tmp_path, None)

    with pytest.raises(ValueError, match="outside"):
        plan_sync("op", local, None, CloudListing((), ()), {}, case_sensitive=True)


def test_parent_move_does_not_move_a_skipped_literal_slash_name(tmp_path: Path) -> None:
    _write(tmp_path, "old/ok", b"data")
    old = _folder("old")
    regular = _file("ok", b"data", parent=old.id)
    baseline = _baseline(tmp_path, old, regular)
    (tmp_path / "old").rename(tmp_path / "new")
    invalid = _file("literal/slash", b"skipped", parent=old.id)

    plan = _plan(tmp_path, old, regular, invalid, baseline=baseline)

    assert not plan.actions and not plan.conflicts
    assert {item.path for item in plan.skipped} == {"old", "old/literal/slash"}
    assert not plan.state.upsert and not plan.state.remove
