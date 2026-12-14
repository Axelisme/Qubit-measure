import hashlib
import io
import os
import shutil
import sys
from pathlib import Path

import pytest
from zcu_tools.utils.data_sync import cli, cloud_index, drive
from zcu_tools.utils.data_sync.drive import (
    CloudItem,
    CloudListing,
    DriveChanges,
    DriveError,
    DriveRelocation,
    DriveWriteResult,
    InvalidPageToken,
)
from zcu_tools.utils.data_sync.state import StateStore

from ._support import invoke, write_file


class _AliasDrive:
    """Expose Drive metadata on the same files that rclone transfers through the alias."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.outside = root.parent / "outside-drive-root"
        self.trash_dir = root.parent / "trash"
        self.tree_reads: list[str] = []
        self.change_reads: list[str] = []
        self._snapshots: dict[str, dict[str, CloudItem]] = {}
        self._sequence = 0

    def _snapshot(self) -> dict[str, CloudItem]:
        return {
            item.id: item
            for folder in (self.root, self.outside, self.trash_dir)
            for item in map(self._item, folder.rglob("*"))
        }

    def _record(self, items: dict[str, CloudItem]) -> str:
        self._sequence += 1
        token = str(self._sequence)
        self._snapshots[token] = items
        return token

    def start_page_token(self) -> str:
        return self._record(self._snapshot())

    def list_changes(self, page_token: str) -> DriveChanges:
        self.change_reads.append(page_token)
        if page_token not in self._snapshots:
            raise InvalidPageToken("Fake Drive rejected the page token.")
        before = self._snapshots[page_token]
        now = self._snapshot()
        # Only metadata changes generate a record, not a folder rename's
        # inherited path changes. The trash folder keeps children's parent IDs.
        trashed = {self._item(path).id for path in self.trash_dir.rglob("*")}
        changes = {
            item_id: None if item_id in trashed else now.get(item_id)
            for item_id in before.keys() | now.keys()
            if before.get(item_id) != now.get(item_id)
        }
        return DriveChanges(changes, self._record(now))

    def invalidate_tokens(self) -> None:
        self._snapshots.clear()

    def resolve_folder(self, prefix: str | None) -> str | None:
        path = self.root / (prefix or "")
        return str(path.stat().st_ino) if path.is_dir() else None

    def _path(self, item_id: str) -> Path:
        return next(
            path
            for path in (self.root, *self.root.rglob("*"))
            if str(path.stat().st_ino) == item_id
        )

    def _item(self, path: Path) -> CloudItem:
        info = path.stat()
        is_dir = path.is_dir()
        return CloudItem(
            str(info.st_ino),
            path.name,
            str(path.parent.stat().st_ino),
            is_dir,
            None if is_dir else info.st_size,
            None
            if is_dir
            else hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest(),
            None if is_dir else info.st_mtime_ns // 1_000_000,
        )

    def list_items(self, folder_id: str) -> CloudListing:
        self.tree_reads.append(folder_id)
        return CloudListing(
            tuple(map(self._item, self._path(folder_id).rglob("*"))), ()
        )

    def list_children(self, folder_ids: set[str]) -> CloudListing:
        return CloudListing(
            tuple(
                self._item(path)
                for folder_id in folder_ids
                for path in self._path(folder_id).iterdir()
            ),
            (),
        )

    def trash(self, item_id: str) -> None:
        self.trash_dir.mkdir(exist_ok=True)
        os.rename(self._path(item_id), self.trash_dir / item_id)

    def create_folder(self, folder_id: str, name: str) -> CloudItem:
        path = self._path(folder_id) / name
        path.mkdir()
        return self._item(path)

    def relocate_many(
        self, changes: list[DriveRelocation]
    ) -> tuple[DriveWriteResult, ...]:
        for change in changes:
            path = self._path(change.item_id)
            parent = (
                self._path(change.new_parent_id)
                if change.new_parent_id
                else path.parent
            )
            os.rename(path, parent / (change.name or path.name))
        return tuple(DriveWriteResult(change.item_id, None) for change in changes)


@pytest.fixture
def alias_drive(
    local_pair: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> _AliasDrive:
    drive = _AliasDrive(local_pair[2])
    # Replace the credential/HTTP boundary; actual content still goes through rclone.
    monkeypatch.setattr(cli, "open_drive", lambda *args: drive)
    return drive


def _set_time(path: Path, seconds: int) -> None:
    os.utime(path, (seconds, seconds))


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
    (cloud / "other/old").rename(cloud / "other/new")

    assert invoke(checkout, "bisync", "chosen") == 0
    assert os.path.samestat(original, (local / "other/old").stat())
    assert invoke(checkout, "bisync", "other") == 0

    assert os.path.samestat(original, (local / "other/new").stat())
    first, second = alias_drive.change_reads
    assert second != first  # The second PATH does not replay the earlier change.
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
    rows = StateStore(checkout.parent / "cache", local, root_id).read(None)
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

    def unexpected_prompt(_: str) -> str:
        pytest.fail("Renames must not prompt for deletion")

    monkeypatch.setattr("builtins.input", unexpected_prompt)
    monkeypatch.setenv("RCLONE_LOG_LEVEL", "DEBUG")
    capfd.readouterr()
    assert invoke(checkout, "bisync", "work") == 0
    output = capfd.readouterr()
    assert "starting with parameters" not in output.err
    assert os.path.samestat(cloud_before, (cloud / "work/folder/new").stat())
    assert os.path.samestat(child_before, (cloud / "work/folder/new/child").stat())
    assert os.path.samestat(local_before, (local / "work/destination/pulled").stat())
    assert not (cloud / "work/old").exists()
    assert not (local / "work/pull").exists()
    assert invoke(checkout, "bisync", "--all") == 0


def test_bisync_resumes_between_parent_and_child_moves(
    local_pair: tuple[Path, Path, Path],
    alias_drive: _AliasDrive,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout, local, cloud = local_pair
    for root in (local, cloud):
        _set_time(write_file(root, "before/sub/item", b"unchanged"), 1_700_000_000)
    assert invoke(checkout, "bisync", "--all") == 0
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

    monkeypatch.setattr(alias_drive, "relocate_many", interrupt)
    assert invoke(checkout, "bisync", "--all") == 1
    assert (cloud / "after/sub/item").is_file()
    assert not (cloud / "before").exists()

    monkeypatch.setattr(alias_drive, "relocate_many", actual_move)
    assert invoke(checkout, "bisync", "--all") == 0
    assert os.path.samestat(before, (cloud / "after/child").stat())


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
def test_bisync_keeps_excluded_children_when_deleting_a_directory(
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
    source, destination = (cloud, local) if target == "local" else (local, cloud)
    excluded = write_file(destination, "run/.DATA-SYNC/secret", b"leave me")
    shutil.rmtree(source / "run")
    (source / "gone").unlink()

    assert invoke(checkout, "bisync", "--all", "--force") == 3
    assert "contains excluded items" in capfd.readouterr().out
    assert excluded.read_bytes() == b"leave me"
    assert not (destination / "run/known").exists()
    assert not (destination / "gone").exists()
    assert invoke(checkout, "bisync", "--all", "--force") == 3
    shutil.rmtree(excluded.parent)
    assert invoke(checkout, "bisync", "--all", "--force") == 0
    assert not (destination / "run").exists()


def test_bisync_preview_lists_the_full_plan_without_changing_trees_or_state(
    local_pair: tuple[Path, Path, Path],
    alias_drive: _AliasDrive,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    checkout, local, cloud = local_pair
    for root in (local, cloud):
        for name in ("before/item", "conflicting", "align", "obsolete"):
            _set_time(write_file(root, name, b"base"), 1_700_000_000)
    assert invoke(checkout, "bisync", "--all") == 0
    root_id = alias_drive.resolve_folder(None)
    assert root_id is not None
    store = StateStore(checkout.parent / "cache", local, root_id)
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

    def unexpected_prompt(_: str) -> str:
        pytest.fail("Dry runs never ask for deletion confirmation")

    monkeypatch.setattr("builtins.input", unexpected_prompt)
    assert invoke(checkout, "bisync", "--all", "--dry-run", "--force") == 3
    preview = capfd.readouterr().out.splitlines()
    assert preview[0] == "Dry run: no changes"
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

    # The HTTP substitute fails after real rclone has already written the file.
    monkeypatch.setattr(alias_drive, "list_children", interrupt)
    assert invoke(checkout, "bisync", "new/missing/scope") == 1
    assert "Lost connection" in capfd.readouterr().err
    original = uploaded.stat()
    monkeypatch.setattr(alias_drive, "list_children", actual_list)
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


@pytest.mark.parametrize(
    "encoding", ["RCLONE_DRIVE_ENCODING", "RCLONE_LOCAL_ENCODING", "remote"]
)
def test_bisync_refuses_custom_encoding_before_changes(
    encoding: str,
    local_pair: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    checkout, local, cloud = local_pair
    account = checkout.parent / "account" / "rclone.conf"
    config = '[lab]\ntype = drive\nclient_id = fake\nclient_secret = fake\ntoken = {"refresh_token": "fake"}\n'
    if encoding == "remote":
        config += "encoding = InvalidUtf8\n"
    else:
        monkeypatch.setenv(encoding, "InvalidUtf8")
    account.write_text(config, encoding="utf-8")
    write_file(local, "pending", b"no changes")

    def unexpected_http(*_: object) -> None:
        pytest.fail("Custom encoding must be rejected before any HTTP request")

    monkeypatch.setattr(drive, "build_opener", unexpected_http)
    assert invoke(checkout, "bisync", "--all") == 1
    assert "encoding" in capfd.readouterr().err.lower()
    assert account.read_text(encoding="utf-8") == config
    assert not (cloud / "pending").exists()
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
