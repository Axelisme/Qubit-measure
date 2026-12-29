import io
import os
import platform
import shutil
import sqlite3
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from zcu_tools.utils.data_sync import cloud_index
from zcu_tools.utils.data_sync.drive import (
    CloudItem,
    CloudListing,
    DriveError,
    DriveRelocation,
    DriveWriteResult,
    SkippedCloudItem,
)
from zcu_tools.utils.data_sync.state import StateStore, user_state_directory

from ._support import AliasDrive as _AliasDrive
from ._support import invoke, write_file


def _set_time(path: Path, seconds: int) -> None:
    os.utime(path, (seconds, seconds))


def _assert_idle_sync(checkout: Path, capfd: pytest.CaptureFixture[str]) -> None:
    capfd.readouterr()
    status = invoke(checkout, "bisync", "--all")
    output = capfd.readouterr()
    assert status == 0, output
    assert output.out.splitlines() == [
        "Summary: move=0 mkdir=0 upload=0 download=0 mtime=0 delete=0"
        " conflicts=0 skipped=0 declined=0"
    ]


@pytest.mark.parametrize(
    ("system", "state_home", "custom"),
    [
        ("Linux", "user-state", False),
        ("Linux", "home/.local/state", False),
        ("Darwin", "home/Library/Application Support", False),
        ("Windows", "local-appdata", False),
        ("Linux", "explicit-state", True),
    ],
)
def test_bisync_keeps_state_outside_the_rclone_cache(
    local_pair: tuple[Path, Path, Path],
    alias_drive: _AliasDrive,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    system: str,
    state_home: str,
    custom: bool,
) -> None:
    checkout, local, cloud = local_pair
    # No CLI option switches the host to another OS for default-path selection.
    monkeypatch.setattr(platform, "system", lambda: system)
    if state_home == "home/.local/state":
        monkeypatch.delenv("XDG_STATE_HOME")
    state_dir = checkout.parent / state_home
    options = ("--state-dir", str(state_dir)) if custom else ()
    if not custom:
        state_dir /= "qubit-measure/result-transfer/bisync-state"

    write_file(local, "original/seed.txt", b"data")
    assert invoke(checkout, "bisync", "--all", *options) == 0
    assert len(list(state_dir.glob("*.sqlite3"))) == 1
    cloud_original = (cloud / "original").stat()
    shutil.rmtree(checkout.parent / "cache")
    (local / "original").rename(local / "renamed")
    capfd.readouterr()

    assert invoke(checkout, "bisync", "--all", "--verbose", *options) == 0

    assert capfd.readouterr().out.splitlines()[:-1] == [
        "Move cloud: 'original' -> 'renamed'"
    ]
    assert os.path.samestat(cloud_original, (cloud / "renamed").stat())
    assert alias_drive.tree_reads == [str(cloud.stat().st_ino)]
    assert alias_drive.change_reads


@pytest.mark.parametrize(
    "damage",
    [
        "not-sqlite",
        "unrelated-sqlite",
        "UPDATE cloud_cursor SET listed_at = 'yesterday'",
        "UPDATE cloud_cursor SET listed_at = -1",
        "UPDATE cloud_cursor SET page_token = ''",
        "UPDATE cloud_index SET is_dir = 2",
        "UPDATE cloud_index SET name = X'61'",
        "UPDATE cloud_index SET md5 = ''",
        "UPDATE synchronized SET is_dir = 2",
        "UPDATE synchronized SET size = -1",
        "UPDATE synchronized SET mtime_ms = 1.5",
        "UPDATE synchronized SET inode = '-1'",
    ],
)
def test_bisync_reports_unreadable_state_and_leaves_both_sides_unchanged(
    local_pair: tuple[Path, Path, Path],
    alias_drive: _AliasDrive,
    capfd: pytest.CaptureFixture[str],
    damage: str,
) -> None:
    checkout, local, cloud = local_pair
    state_dir = checkout.parent / "state"
    options = ("--all", "--state-dir", str(state_dir))
    write_file(local, "previous", b"last sync")
    assert invoke(checkout, "bisync", *options) == 0
    (record,) = state_dir.glob("*.sqlite3")
    if damage == "not-sqlite":
        record.write_bytes(b"not a database")
    elif damage == "unrelated-sqlite":
        record.unlink()
        with closing(sqlite3.connect(record)) as db:
            db.execute("CREATE TABLE unrelated (value INTEGER)")
    else:
        with closing(sqlite3.connect(record)) as db, db:
            db.execute(damage)
    unreadable = record.read_bytes()
    (local / "previous").unlink()
    write_file(local, "upload", b"local only")
    write_file(cloud, "download", b"cloud only")
    capfd.readouterr()

    status = invoke(checkout, "bisync", *options, "--force")

    out = capfd.readouterr()
    assert status == 1, out
    assert str(record) in out.err
    assert "Deleting it" in out.err and "first-run" in out.err
    assert "deleted files can be copied back" in out.err
    assert {path.name: path.read_bytes() for path in local.iterdir()} == {
        "upload": b"local only"
    }
    assert {path.name: path.read_bytes() for path in cloud.iterdir()} == {
        "previous": b"last sync",
        "download": b"cloud only",
    }
    assert record.read_bytes() == unreadable


@pytest.mark.parametrize("local_deleted", [True, False])
def test_bisync_treats_identical_cloud_replacement_as_a_change(
    local_pair: tuple[Path, Path, Path],
    alias_drive: _AliasDrive,
    capfd: pytest.CaptureFixture[str],
    local_deleted: bool,
) -> None:
    checkout, local, cloud = local_pair
    original = write_file(cloud, "item", b"identical bytes")
    timestamp = 1_700_000_000
    _set_time(original, timestamp)
    assert invoke(checkout, "bisync", "--all") == 0
    old_id = original.stat().st_ino
    original.rename(
        cloud.parent / "old-item"
    )  # Keep the old inode from being recycled.
    replacement = write_file(cloud, "item", b"identical bytes")
    _set_time(replacement, timestamp + int(not local_deleted))
    if local_deleted:
        (local / "item").unlink()
    capfd.readouterr()

    assert invoke(checkout, "bisync", "--all", "--force") == (3 if local_deleted else 0)
    output = capfd.readouterr().out
    assert replacement.is_file()
    assert not alias_drive.trash_dir.exists()
    if local_deleted:
        assert "Conflict 'item'" in output and "cloud=modified" in output
        assert not (local / "item").exists()
    else:
        assert "download=0 mtime=0 delete=0 conflicts=0" in output
        assert (local / "item").stat().st_mtime == timestamp
    root_id = alias_drive.resolve_folder(None)
    assert root_id is not None
    stored = StateStore(user_state_directory(), local, root_id).read(None)
    assert stored["item"].cloud_id == str(
        old_id if local_deleted else replacement.stat().st_ino
    )


def test_bisync_is_idle_after_upload_even_before_the_feed_catches_up(
    local_pair: tuple[Path, Path, Path],
    alias_drive: _AliasDrive,
    capfd: pytest.CaptureFixture[str],
) -> None:
    checkout, local, cloud = local_pair
    write_file(local, "original/seed.txt", b"new upload")
    alias_drive.hold_changes()
    assert invoke(checkout, "bisync", "--all") == 0
    assert (cloud / "original/seed.txt").read_bytes() == b"new upload"

    _assert_idle_sync(checkout, capfd)

    alias_drive.release_changes()
    _assert_idle_sync(checkout, capfd)
    assert alias_drive.tree_reads == [str(cloud.stat().st_ino)]


def test_bisync_moves_an_uploaded_folder_once_while_the_feed_lags(
    local_pair: tuple[Path, Path, Path],
    alias_drive: _AliasDrive,
    capfd: pytest.CaptureFixture[str],
) -> None:
    checkout, local, cloud = local_pair
    write_file(local, "original/seed.txt", b"file")
    (local / "destination").mkdir()
    alias_drive.hold_changes()
    assert invoke(checkout, "bisync", "--all") == 0
    before = (cloud / "original").stat()
    (local / "original").rename(local / "destination/renamed")
    capfd.readouterr()

    status = invoke(checkout, "bisync", "--all", "--verbose")

    output = capfd.readouterr().out.splitlines()
    assert status == 0, output
    assert output[:-1] == ["Move cloud: 'original' -> 'destination/renamed'"]
    assert os.path.samestat(before, (cloud / "destination/renamed").stat())
    _assert_idle_sync(checkout, capfd)
    alias_drive.release_changes()
    _assert_idle_sync(checkout, capfd)


def test_bisync_does_not_download_its_own_trash_while_the_feed_lags(
    local_pair: tuple[Path, Path, Path],
    alias_drive: _AliasDrive,
    capfd: pytest.CaptureFixture[str],
) -> None:
    checkout, local, cloud = local_pair
    for root in (local, cloud):
        _set_time(write_file(root, "gone/sub/file", b"will be trashed"), 1_700_000_000)
    assert invoke(checkout, "bisync", "--all") == 0
    alias_drive.hold_changes()
    shutil.rmtree(local / "gone")
    assert invoke(checkout, "bisync", "--all", "--force") == 0
    assert not (cloud / "gone").exists()

    _assert_idle_sync(checkout, capfd)
    alias_drive.release_changes()
    _assert_idle_sync(checkout, capfd)
    assert not (local / "gone").exists()


def test_bisync_uploads_new_content_without_a_stale_download_or_conflict(
    local_pair: tuple[Path, Path, Path],
    alias_drive: _AliasDrive,
    capfd: pytest.CaptureFixture[str],
) -> None:
    checkout, local, cloud = local_pair
    for root in (local, cloud):
        _set_time(write_file(root, "file", b"old"), 1_700_000_000)
    assert invoke(checkout, "bisync", "--all") == 0
    alias_drive.hold_changes()
    _set_time(write_file(local, "file", b"longer new content"), 1_700_000_001)
    assert invoke(checkout, "bisync", "--all") == 0
    assert (cloud / "file").read_bytes() == b"longer new content"

    _assert_idle_sync(checkout, capfd)
    alias_drive.release_changes()
    _assert_idle_sync(checkout, capfd)
    assert (local / "file").read_bytes() == b"longer new content"


def test_bisync_scoped_upload_under_a_parent_not_yet_in_the_feed(
    local_pair: tuple[Path, Path, Path],
    alias_drive: _AliasDrive,
    capfd: pytest.CaptureFixture[str],
) -> None:
    checkout, local, cloud = local_pair
    write_file(alias_drive.outside, "incoming/untouched/file", b"external content")
    assert invoke(checkout, "bisync", "--all") == 0
    alias_drive.hold_changes()
    (alias_drive.outside / "incoming").rename(cloud / "incoming")
    write_file(local, "incoming/selected/upload", b"local content")
    assert invoke(checkout, "bisync", "incoming/selected") == 0
    assert (cloud / "incoming/selected/upload").read_bytes() == b"local content"
    capfd.readouterr()

    status = invoke(checkout, "bisync", "incoming/selected")

    assert status == 0, capfd.readouterr()
    alias_drive.release_changes()
    assert invoke(checkout, "bisync", "--all") == 0
    assert (local / "incoming/untouched/file").read_bytes() == b"external content"


@pytest.mark.parametrize("sibling", ["folder", "file", "shortcut", "case-only"])
def test_bisync_refuses_an_ambiguous_path_component_before_writes(
    local_pair: tuple[Path, Path, Path],
    alias_drive: _AliasDrive,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    sibling: str,
) -> None:
    checkout, local, cloud = local_pair
    cloud_only = write_file(cloud, "team/runs/cloud-only", b"do not download")
    actual_list = alias_drive.list_items

    def list_with_sibling(folder_id: str) -> CloudListing:
        listing = actual_list(folder_id)
        folder = next(item for item in listing.items if item.name == "team")
        if sibling == "shortcut":
            shortcut = SkippedCloudItem(
                "shortcut",
                "team",
                folder.parent_id,
                "application/vnd.google-apps.shortcut",
            )
            return replace(listing, skipped=(*listing.skipped, shortcut))
        other = CloudItem(
            "sibling",
            "TEAM" if sibling == "case-only" else "team",
            folder.parent_id,
            sibling != "file",
            None,
            None,
            None,
        )
        return replace(listing, items=(*listing.items, other))

    # A filesystem alias cannot represent distinct Drive items sharing a name.
    monkeypatch.setattr(alias_drive, "list_items", list_with_sibling)
    # The local root is empty, so case detection uses its conservative fallback.
    assert invoke(checkout, "bisync", "team/runs", "--force") == 1
    output = capfd.readouterr()
    assert "'team'" in output.err
    assert "case" in output.err if sibling == "case-only" else "duplicate" in output.err
    assert not list(local.iterdir())
    assert cloud_only.read_bytes() == b"do not download"
    assert not list(user_state_directory().glob("*.sqlite3"))


def test_unchanged_scoped_sync_reads_changes_without_listing(
    local_pair: tuple[Path, Path, Path], alias_drive: _AliasDrive
) -> None:
    checkout, local, cloud = local_pair
    for root in (local, cloud):
        _set_time(write_file(root, "inside/file", b"unchanged"), 1_700_000_000)
    assert invoke(checkout, "bisync", "inside") == 0
    initial_listings = alias_drive.tree_reads.copy()

    assert invoke(checkout, "bisync", "inside") == 0

    assert alias_drive.change_reads
    assert alias_drive.tree_reads == initial_listings == [str(cloud.stat().st_ino)]


def test_scoped_sync_keeps_other_changes_after_advancing_the_feed(
    local_pair: tuple[Path, Path, Path], alias_drive: _AliasDrive
) -> None:
    checkout, local, cloud = local_pair
    for root in (local, cloud):
        _set_time(write_file(root, "other/old/child", b"untouched"), 1_700_000_000)
        (root / "chosen").mkdir()
    assert invoke(checkout, "bisync", "other") == 0
    alias_drive.tree_reads.clear()
    original = (local / "other/old").stat()
    alias_drive.hold_changes()
    (cloud / "other/old").rename(cloud / "other/new")
    assert invoke(checkout, "bisync", "other") == 0
    assert os.path.samestat(original, (local / "other/old").stat())

    alias_drive.release_changes()
    assert invoke(checkout, "bisync", "chosen") == 0
    assert os.path.samestat(original, (local / "other/old").stat())
    assert invoke(checkout, "bisync", "other") == 0

    assert os.path.samestat(original, (local / "other/new").stat())
    waiting, received, next_scope = alias_drive.change_reads
    assert (
        len({waiting, received, next_scope}) == 3
    )  # Each scope resumes from the saved token.
    assert alias_drive.tree_reads == []


@pytest.mark.parametrize("origin", ["outside", "trash"])
def test_only_a_folder_entering_the_root_is_listed_to_recover_its_children(
    local_pair: tuple[Path, Path, Path], alias_drive: _AliasDrive, origin: str
) -> None:
    checkout, local, cloud = local_pair
    if origin == "outside":
        write_file(alias_drive.outside, "folder/nested/child", b"existing subtree")
        source = alias_drive.outside / "folder"
    else:
        write_file(cloud, "folder/nested/child", b"existing subtree")
        folder_id = str((cloud / "folder").stat().st_ino)
        alias_drive.trash(folder_id)
        source = alias_drive.trash_dir / folder_id
    assert invoke(checkout, "bisync", "--all") == 0
    alias_drive.tree_reads.clear()
    # Account-wide changes with an unindexed parent must not be imported or listed.
    write_file(alias_drive.outside, "unrelated/child", b"not part of sync")
    assert invoke(checkout, "bisync", "--all") == 0
    assert list(local.iterdir()) == []
    assert alias_drive.tree_reads == []

    folder_id = str(source.stat().st_ino)
    source.rename(cloud / "folder")
    assert invoke(checkout, "bisync", "--all") == 0

    assert alias_drive.tree_reads == [folder_id]
    assert (local / "folder/nested/child").read_bytes() == b"existing subtree"
    assert invoke(checkout, "bisync", "--all") == 0
    assert alias_drive.tree_reads == [folder_id]


def test_rebuilds_index_when_drive_rejects_the_cursor(
    local_pair: tuple[Path, Path, Path], alias_drive: _AliasDrive
) -> None:
    checkout, local, cloud = local_pair
    write_file(cloud, "removed", b"before")
    assert invoke(checkout, "bisync", "--all") == 0
    alias_drive.invalidate_tokens()
    alias_drive.tree_reads.clear()
    write_file(cloud, "added", b"after")
    (cloud / "removed").unlink()

    assert invoke(checkout, "bisync", "--all", "--force") == 0
    assert alias_drive.tree_reads == [str(cloud.stat().st_ino)]
    assert not (local / "removed").exists()
    assert (local / "added").read_bytes() == b"after"
    assert invoke(checkout, "bisync", "--all") == 0
    assert len(alias_drive.tree_reads) == 1  # The replacement cursor works.


def test_rebuilds_after_24_hours_from_listing_not_from_last_poll(
    local_pair: tuple[Path, Path, Path],
    alias_drive: _AliasDrive,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout, _, cloud = local_pair
    now = 1_700_000_000
    # The wall clock is an external input; the CLI has no switch to change it.
    # No CLI option advances the clock used to age the saved listing.
    monkeypatch.setattr(cloud_index, "time", lambda: now)
    assert invoke(checkout, "bisync", "--all") == 0
    now += 24 * 60 * 60
    assert invoke(checkout, "bisync", "--all") == 0
    root_id = str(cloud.stat().st_ino)
    assert alias_drive.tree_reads == [root_id]

    now += 1
    assert invoke(checkout, "bisync", "--all") == 0

    assert alias_drive.tree_reads == [root_id, root_id]
    assert len(alias_drive.change_reads) == 1


def test_cancelled_refresh_replays_cursor_and_both_entering_subtrees(
    local_pair: tuple[Path, Path, Path],
    alias_drive: _AliasDrive,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout, local, cloud = local_pair
    for name in ("one", "two"):
        write_file(alias_drive.outside, f"{name}/child", name.encode())
    assert invoke(checkout, "bisync", "--all") == 0
    alias_drive.tree_reads.clear()
    for name in ("one", "two"):
        (alias_drive.outside / name).rename(cloud / name)

    list_items = alias_drive.list_items

    def interrupt_second_subtree(folder_id: str) -> CloudListing:
        # Interrupt the external listing after one entering subtree was read.
        if alias_drive.tree_reads:
            raise KeyboardInterrupt
        return list_items(folder_id)

    with monkeypatch.context() as patch:
        # The CLI cannot cancel between two particular Drive responses on demand.
        patch.setattr(alias_drive, "list_items", interrupt_second_subtree)
        assert invoke(checkout, "bisync", "--all") == 130
    assert len(alias_drive.tree_reads) == 1
    assert list(local.iterdir()) == []

    assert invoke(checkout, "bisync", "--all") == 0
    first, retried = alias_drive.change_reads
    assert retried == first
    assert (local / "one/child").read_bytes() == b"one"
    assert (local / "two/child").read_bytes() == b"two"


def test_bisync_adopts_existing_data_and_batches_each_direction(
    local_pair: tuple[Path, Path, Path],
    alias_drive: _AliasDrive,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    checkout, local, cloud = local_pair
    for name in ("edit-local", "edit-cloud"):
        for root in (local, cloud):
            _set_time(write_file(root, name, b"old"), 1_700_000_000)
    assert invoke(checkout, "bisync", "--all") == 0
    capfd.readouterr()

    changes = {
        "edit-local": (local, b"new"),
        "edit-cloud": (cloud, b"new"),
        "# local ": (local, b"local only"),
        ";cloud": (cloud, b"cloud only"),
    }
    for name, (root, data) in changes.items():
        # The edit keeps size and falls within Drive's default mtime tolerance.
        path = write_file(root, name, data)
        stamp = 1_700_000_000_500_000_000
        os.utime(path, ns=(stamp, stamp))
    monkeypatch.setenv("RCLONE_LOG_LEVEL", "DEBUG")
    assert invoke(checkout, "bisync", "--all") == 0
    copies = [
        line
        for line in capfd.readouterr().err.splitlines()
        if "starting with parameters" in line and '"copy"' in line
    ]
    assert len(copies) == 2
    assert all(
        '"--files-from-raw"' in line and '"--transfers"' not in line for line in copies
    )
    root_id = alias_drive.resolve_folder(None)
    assert root_id is not None
    rows = StateStore(user_state_directory(), local, root_id).read(None)
    for name, (_, data) in changes.items():
        assert (local / name).read_bytes() == (cloud / name).read_bytes() == data
        assert (local / name).stat().st_mtime_ns == (cloud / name).stat().st_mtime_ns
        assert rows[name].cloud_id == str((cloud / name).stat().st_ino)


def test_bisync_moves_directories_and_nested_items_in_place(
    local_pair: tuple[Path, Path, Path],
    alias_drive: _AliasDrive,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    checkout, local, cloud = local_pair
    for root in (local, cloud):
        _set_time(write_file(root, "work/old/sub/child.txt", b"one"), 1_700_000_000)
        _set_time(write_file(root, "work/pull/data.txt", b"two"), 1_700_000_000)
    assert invoke(checkout, "bisync", "--all") == 0
    cloud_before = (cloud / "work/old").stat()
    child_before = (cloud / "work/old/sub").stat()
    local_before = (local / "work/pull").stat()
    (local / "work/folder").mkdir()
    (local / "work/old").rename(local / "work/folder/new")
    (local / "work/folder/new/sub").rename(local / "work/folder/new/child")
    (cloud / "work/destination").mkdir()
    (cloud / "work/pull").rename(cloud / "work/destination/pulled")

    monkeypatch.setenv("RCLONE_LOG_LEVEL", "DEBUG")
    capfd.readouterr()
    assert invoke(checkout, "bisync", "work") == 0
    output = capfd.readouterr()
    assert "starting with parameters" not in output.err
    assert "Deletions:" not in output.out
    assert os.path.samestat(cloud_before, (cloud / "work/folder/new").stat())
    assert os.path.samestat(child_before, (cloud / "work/folder/new/child").stat())
    assert os.path.samestat(local_before, (local / "work/destination/pulled").stat())
    assert not (cloud / "work/old").exists()
    assert not (local / "work/pull").exists()
    assert invoke(checkout, "bisync", "--all") == 0


@pytest.mark.parametrize("target", ["local", "cloud"])
def test_bisync_moves_a_child_out_before_moving_the_parent_into_it(
    local_pair: tuple[Path, Path, Path],
    alias_drive: _AliasDrive,
    capfd: pytest.CaptureFixture[str],
    target: str,
) -> None:
    checkout, local, cloud = local_pair
    write_file(local, "A/B/child", b"child")
    write_file(local, "A/parent", b"parent")
    assert invoke(checkout, "bisync", "--all") == 0
    source, destination = (cloud, local) if target == "local" else (local, cloud)
    original_a, original_b = (destination / "A").stat(), (destination / "A/B").stat()
    (source / "A/B").rename(source / "B")
    (source / "A").rename(source / "B/A")

    assert invoke(checkout, "bisync", "--all") == 0
    assert os.path.samestat(original_a, (destination / "B/A").stat())
    assert os.path.samestat(original_b, (destination / "B").stat())
    assert (destination / "B/A/parent").read_bytes() == b"parent"
    assert (destination / "B/child").read_bytes() == b"child"
    assert not (destination / "A").exists()
    _assert_idle_sync(checkout, capfd)


@pytest.mark.parametrize("cycle", [False, True])
def test_bisync_reports_unorderable_moves_without_changing_their_subtrees(
    local_pair: tuple[Path, Path, Path],
    alias_drive: _AliasDrive,
    capfd: pytest.CaptureFixture[str],
    cycle: bool,
) -> None:
    checkout, local, cloud = local_pair
    names = ("A", "B") if cycle else ("A",)
    for name in names:
        write_file(local, f"{name}/item", name.encode())
    assert invoke(checkout, "bisync", "--all") == 0
    root_id = alias_drive.resolve_folder(None)
    assert root_id is not None
    store = StateStore(user_state_directory(), local, root_id)
    baseline = store.read(None)
    # Each destination requires a replacement for a still-occupied parent.
    targets = dict(zip(names, reversed(names), strict=True))
    for name in names:
        (cloud / name).rename(cloud / (name + "-temporary"))
        (cloud / name / "new").mkdir(parents=True)
    for name, parent in targets.items():
        (cloud / (name + "-temporary")).rename(cloud / parent / "new" / name)
    write_file(local, "unrelated", b"still upload")
    capfd.readouterr()

    assert invoke(checkout, "bisync", "--all", "--force") == 3
    output = capfd.readouterr().out
    for name, parent in targets.items():
        assert f"Conflict {name!r}" in output
        assert (local / name / "item").read_bytes() == name.encode()
        assert not (local / name / "new").exists()
        assert (cloud / parent / "new" / name / "item").read_bytes() == name.encode()
    assert (cloud / "unrelated").read_bytes() == b"still upload"
    assert {
        p: row for p, row in store.read(None).items() if p != "unrelated"
    } == baseline


def test_bisync_resumes_between_parent_and_child_moves_with_a_lagging_feed(
    local_pair: tuple[Path, Path, Path],
    alias_drive: _AliasDrive,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    checkout, local, cloud = local_pair
    for root in (local, cloud):
        _set_time(write_file(root, "before/sub/item", b"unchanged"), 1_700_000_000)
    assert invoke(checkout, "bisync", "--all") == 0
    alias_drive.hold_changes()
    before = (cloud / "before/sub").stat()
    (local / "before").rename(local / "after")
    (local / "after/sub").rename(local / "after/child")
    actual_move = alias_drive.relocate_many

    def interrupt(changes: list[DriveRelocation]) -> tuple[DriveWriteResult, ...]:
        if any(change.item_id == str(before.st_ino) for change in changes):
            return tuple(
                DriveWriteResult(change.item_id, "Simulated outage")
                for change in changes
            )
        return actual_move(changes)

    with monkeypatch.context() as patch:
        # Reproduce a transport outage on only the child batch; the CLI cannot inject one.
        patch.setattr(alias_drive, "relocate_many", interrupt)
        assert invoke(checkout, "bisync", "--all") == 1
    assert (cloud / "after/sub/item").is_file()
    assert not (cloud / "before").exists()

    assert "Simulated outage" in capfd.readouterr().err
    status = invoke(checkout, "bisync", "--all", "--verbose")

    output = capfd.readouterr().out.splitlines()
    assert status == 0, output
    assert output[:-1] == ["Move cloud: 'after/sub' -> 'after/child'"]
    assert os.path.samestat(before, (cloud / "after/child").stat())
    _assert_idle_sync(checkout, capfd)


def test_bisync_retries_declined_deletion_inside_a_moved_directory(
    local_pair: tuple[Path, Path, Path],
    alias_drive: _AliasDrive,
) -> None:
    checkout, local, cloud = local_pair
    for root in (local, cloud):
        _set_time(write_file(root, "before/delete", b"old"), 1_700_000_000)
    assert invoke(checkout, "bisync", "--all") == 0
    (local / "before").rename(local / "after")
    (local / "after/delete").unlink()
    assert invoke(checkout, "bisync", "--all") == 3
    assert (cloud / "after/delete").is_file()
    assert invoke(checkout, "bisync", "--all", "--force") == 0
    assert not (cloud / "after/delete").exists()


@pytest.mark.parametrize(
    ("reply", "flags", "status"),
    [("y", (), 0), ("n", (), 3), ("", (), 3), (None, (), 3), ("n", ("--force",), 0)],
)
def test_bisync_confirms_only_deletions_and_preserves_refused_baseline(
    reply: str | None,
    flags: tuple[str, ...],
    status: int,
    local_pair: tuple[Path, Path, Path],
    alias_drive: _AliasDrive,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    checkout, local, cloud = local_pair
    for root in (local, cloud):
        for name in ("cloud-delete", "local-delete"):
            _set_time(write_file(root, name, b"old"), 1_700_000_000)
    assert invoke(checkout, "bisync", "--all") == 0
    cloud_id = str((cloud / "cloud-delete").stat().st_ino)
    (local / "cloud-delete").unlink()
    (cloud / "local-delete").unlink()
    write_file(local, "unrelated", b"copied regardless")
    capfd.readouterr()

    class Terminal(io.StringIO):
        def isatty(self) -> bool:
            return True

    if reply is not None:
        monkeypatch.setattr(sys, "stdin", Terminal(reply + "\n"))
        monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    assert invoke(checkout, "bisync", "--all", *flags) == status
    output = capfd.readouterr().out
    assert ("Delete 2 files? [y/N]" in output) == (reply is not None and not flags)
    assert "local=1" in output and "cloud=1" in output
    assert (cloud / "unrelated").read_bytes() == b"copied regardless"
    trash = cloud.parent / "trash" / cloud_id
    if status == 3:
        assert (cloud / "cloud-delete").is_file()
        assert (local / "local-delete").is_file()
        assert not trash.exists()
        assert invoke(checkout, "bisync", "--all", "--force") == 0
    assert not (cloud / "cloud-delete").exists()
    assert not (local / "local-delete").exists()
    assert trash.read_bytes() == b"old"


@pytest.mark.parametrize("target", ["local", "cloud"])
def test_bisync_keeps_the_entire_directory_conflict_when_it_contains_exclusions(
    target: str,
    local_pair: tuple[Path, Path, Path],
    alias_drive: _AliasDrive,
    capfd: pytest.CaptureFixture[str],
) -> None:
    checkout, local, cloud = local_pair
    for root in (local, cloud):
        _set_time(write_file(root, "run/known", b"sync me"), 1_700_000_000)
        _set_time(write_file(root, "gone", b"unrelated"), 1_700_000_000)
    assert invoke(checkout, "bisync", "--all") == 0
    root_id = alias_drive.resolve_folder(None)
    assert root_id is not None
    store = StateStore(user_state_directory(), local, root_id)
    baseline = store.read(None)
    source, destination = (cloud, local) if target == "local" else (local, cloud)
    excluded = write_file(destination, "run/.DATA-SYNC/secret", b"leave me")
    lock = write_file(destination, "run/running.lock", b"leave this too")
    shutil.rmtree(source / "run")
    (source / "gone").unlink()

    assert invoke(checkout, "bisync", "--all", "--force") == 3
    assert "contains excluded items" in capfd.readouterr().out
    assert excluded.read_bytes() == b"leave me"
    assert lock.read_bytes() == b"leave this too"
    assert (destination / "run/known").read_bytes() == b"sync me"
    assert not (source / "run").exists()
    assert not (destination / "gone").exists()
    assert store.read(None) == {
        path: row for path, row in baseline.items() if path != "gone"
    }
    assert invoke(checkout, "bisync", "--all", "--force") == 3
    shutil.rmtree(excluded.parent)
    lock.unlink()
    assert invoke(checkout, "bisync", "--all", "--force") == 0
    assert not (destination / "run").exists()


def test_bisync_reports_transfer_batches(
    local_pair: tuple[Path, Path, Path],
    alias_drive: _AliasDrive,
    capfd: pytest.CaptureFixture[str],
) -> None:
    checkout, local, cloud = local_pair
    write_file(local, "up", b"abc")
    write_file(local, "more", b"de")
    write_file(cloud, "down", b"data")
    capfd.readouterr()

    assert invoke(checkout, "bisync", "--all") == 0
    output = capfd.readouterr()
    plan = output.out.split("Summary:")[0]
    assert "upload=2 (5 bytes)" in plan
    assert "download=1 (4 bytes)" in plan
    assert "'up'" not in plan and "'down'" not in plan
    assert "Uploading" in plan and "Downloading" in plan
    _assert_idle_sync(checkout, capfd)


@pytest.mark.parametrize("upload", [True, False])
@pytest.mark.parametrize("terminal", ["stdout", "stderr"])
def test_bisync_logs_each_direction_when_one_stream_is_redirected(
    local_pair: tuple[Path, Path, Path],
    alias_drive: _AliasDrive,
    capfd: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    upload: bool,
    terminal: str,
) -> None:
    checkout, local, cloud = local_pair
    write_file(local if upload else cloud, "item", b"data")
    monkeypatch.setattr(getattr(sys, terminal), "isatty", lambda: True)
    capfd.readouterr()

    assert invoke(checkout, "bisync", "--all", "--verbose") == 0
    output = capfd.readouterr()
    assert (
        "Upload cloud: 'item'" if upload else "Download local: 'item'"
    ) in output.out
    assert ("Uploading" if upload else "Downloading") in output.out
    assert "Transferred:" in output.err
    assert "\x1b" not in output.out + output.err


def test_bisync_preview_lists_the_full_plan_without_changing_trees_or_state(
    local_pair: tuple[Path, Path, Path],
    alias_drive: _AliasDrive,
    capfd: pytest.CaptureFixture[str],
) -> None:
    checkout, local, cloud = local_pair
    for root in (local, cloud):
        for name in ("before/item", "conflicting", "align", "obsolete"):
            _set_time(write_file(root, name, b"base"), 1_700_000_000)
    assert invoke(checkout, "bisync", "--all") == 0
    root_id = alias_drive.resolve_folder(None)
    assert root_id is not None
    store = StateStore(user_state_directory(), local, root_id)
    baseline = store.read(None)
    (local / "before").rename(local / "after")
    (cloud / "obsolete").unlink()
    write_file(local, "up", b"one side")
    write_file(cloud, "down", b"other side")
    write_file(cloud, "not／representable", b"keep here")
    _set_time(write_file(local, "conflicting", b"local"), 1_700_000_001)
    _set_time(write_file(cloud, "conflicting", b"cloud"), 1_700_000_002)
    _set_time(local / "align", 1_700_000_003)
    capfd.readouterr()

    assert invoke(checkout, "bisync", "--all", "--dry-run") == 3
    preview = capfd.readouterr().out.splitlines()
    assert preview[0] == "Dry run: no changes"
    assert not any(line.startswith("Deletions:") for line in preview)
    for line in (
        "Move cloud: 'before' -> 'after'",
        "Upload cloud: 'up'",
        "Download local: 'down'",
        "Delete local: 'obsolete'",
        "Conflict 'conflicting':",
        "Skipped 'not／representable':",
        "Mtime local: 'align'",
    ):
        assert any(entry.startswith(line) for entry in preview)
    assert preview[-1].startswith("Summary:")
    assert (cloud / "before/item").is_file() and not (cloud / "after").exists()
    assert (local / "obsolete").is_file()
    assert not (cloud / "up").exists() and not (local / "down").exists()
    assert (local / "align").stat().st_mtime == 1_700_000_003
    assert store.read(None) == baseline

    assert invoke(checkout, "bisync", "--all", "--force") == 3
    assert (cloud / "up").read_bytes() == b"one side"
    assert (local / "down").read_bytes() == b"other side"
    assert (local / "conflicting").read_bytes() == b"local"
    assert (cloud / "conflicting").read_bytes() == b"cloud"
    assert (local / "align").stat().st_mtime == (cloud / "align").stat().st_mtime
    shutil.copy2(local / "conflicting", cloud / "conflicting")
    assert invoke(checkout, "bisync", "--all") == 0


def test_bisync_reuses_folders_created_before_checkpoint_with_a_lagging_feed(
    local_pair: tuple[Path, Path, Path],
    alias_drive: _AliasDrive,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout, local, cloud = local_pair
    for name in ("first", "second"):
        (local / name).mkdir()
    assert invoke(checkout, "bisync", "--all") == 0
    parents = {str((cloud / name).stat().st_ino) for name in ("first", "second")}
    for name in ("first", "second"):
        (local / name / "new").mkdir()
    alias_drive.hold_changes()
    actual_create = alias_drive.create_folder

    def create_then_interrupt(parent_id: str, name: str) -> CloudItem:
        actual_create(parent_id, name)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        # Stop after the external write, at a point no CLI option can reach.
        patch.setattr(alias_drive, "create_folder", create_then_interrupt)
        assert invoke(checkout, "bisync", "--all") == 130
    (created,) = cloud.glob("*/new")
    original = created.stat()
    reads: list[set[str]] = []
    actual_list = alias_drive.list_children

    def record_children(ids: set[str]) -> CloudListing:
        reads.append(ids)
        return actual_list(ids)

    # The local alias hides HTTP request grouping; observe the Drive listing boundary.
    monkeypatch.setattr(alias_drive, "list_children", record_children)
    assert invoke(checkout, "bisync", "--all") == 0
    assert os.path.samestat(created.stat(), original)
    assert {str(path.relative_to(cloud)) for path in cloud.glob("*/new")} == {
        "first/new",
        "second/new",
    }
    assert reads == [parents]
    reads.clear()
    assert invoke(checkout, "bisync", "--all") == 0
    assert reads == []


def test_bisync_recovers_after_upload_was_applied_before_checkpoint(
    local_pair: tuple[Path, Path, Path],
    alias_drive: _AliasDrive,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    checkout, local, cloud = local_pair
    write_file(local, "new/missing/scope/upload", b"uploaded before interruption")
    actual_list = alias_drive.list_children

    uploaded = cloud / "new/missing/scope/upload"

    def interrupt(folder_ids: set[str]) -> CloudListing:
        if uploaded.exists():
            raise DriveError("Lost connection before reading uploaded metadata")
        return actual_list(folder_ids)

    with monkeypatch.context() as patch:
        # The CLI cannot fail only the metadata read after rclone has uploaded.
        patch.setattr(alias_drive, "list_children", interrupt)
        assert invoke(checkout, "bisync", "new/missing/scope") == 1
    assert "Lost connection" in capfd.readouterr().err
    original = uploaded.stat()
    monkeypatch.setenv("RCLONE_LOG_LEVEL", "DEBUG")

    assert invoke(checkout, "bisync", "new/missing/scope") == 0
    assert uploaded.read_bytes() == b"uploaded before interruption"
    assert os.path.samestat(original, uploaded.stat())
    assert "starting with parameters" not in capfd.readouterr().err


@pytest.mark.parametrize("with_witness", [False, True])
def test_bisync_uses_read_only_case_probe_with_conservative_fallback(
    with_witness: bool,
    local_pair: tuple[Path, Path, Path],
    alias_drive: _AliasDrive,
    capfd: pytest.CaptureFixture[str],
) -> None:
    checkout, local, cloud = local_pair
    upper = write_file(cloud, "123/456/Case.txt", b"upper")
    if (upper.parent / "case.txt").exists():
        pytest.skip(
            "The filesystem-backed fake Drive needs to represent distinct case variants"
        )
    write_file(cloud, "123/456/case.txt", b"lower")
    if with_witness:
        write_file(local, "witness", b"not in scope")
    capfd.readouterr()
    assert invoke(checkout, "bisync", "123/456", "--dry-run") == 0
    output = capfd.readouterr().out
    assert ("Download local:" in output) == with_witness
    assert ("case-insensitive name collision" in output) != with_witness
    assert not (local / "123").exists()
    assert not (checkout.parent / "cache").exists()


def test_bisync_requires_a_usable_drive_remote_before_changes(
    local_pair: tuple[Path, Path, Path],
    capfd: pytest.CaptureFixture[str],
) -> None:
    checkout, local, cloud = local_pair
    write_file(local, "pending", b"no changes")
    assert invoke(checkout, "bisync", "--all") == 1
    error = capfd.readouterr().err
    assert "type drive" in error and "docs/data-sync.md" in error
    assert not (cloud / "pending").exists()
    assert not (checkout.parent / "cache").exists()
