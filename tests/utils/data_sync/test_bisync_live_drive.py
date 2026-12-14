import configparser
import hashlib
import json
import os
import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from uuid import uuid4

import pytest
from zcu_tools.utils.data_sync import rclone
from zcu_tools.utils.data_sync.drive import (
    CloudItem,
    CloudListing,
    DriveChanges,
    DriveClient,
    DriveRelocation,
)
from zcu_tools.utils.data_sync.settings import (
    STATE_DIR,
    SyncSettings,
    save_settings,
    validate_remote_root,
)

from ._support import invoke, write_file

# The pinned binary emits this on startup at DEBUG level, even for a no-op copy.
_RCLONE_START = "starting with parameters"


@dataclass(frozen=True)
class _LiveDrivePair:
    checkout: Path
    labdata: Path
    drive: DriveClient
    folder_id: str
    remote: str
    binary: Path

    def bisync(self, *options: str) -> int:
        """Sync the disposable roots using an isolated state directory."""
        return invoke(
            self.checkout,
            "bisync",
            "--all",
            "--state-dir",
            str(self.checkout.parent / "state"),
            *options,
        )

    def run_rclone(self, *args: str) -> str:
        """Run a test-side operation with the same isolated Drive remote as the CLI."""
        result = rclone.run_cli(
            self.binary,
            self.checkout.parent / "account",
            list(args),
            capture_output=True,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout


def _bind_config(config_path: Path, remote_name: str, folder_id: str) -> None:
    """Keep only the OAuth settings and pin the remote to the disposable folder ID."""
    source = configparser.ConfigParser(interpolation=None, default_section="")
    with config_path.open(encoding="utf-8") as stream:
        source.read_file(stream)
    original = source[remote_name]
    scoped = configparser.ConfigParser(interpolation=None, default_section="")
    scoped[remote_name] = {
        key: original[key] for key in ("type", "client_id", "client_secret", "token")
    }
    scoped[remote_name]["root_folder_id"] = folder_id
    with config_path.open("w", encoding="utf-8") as stream:
        scoped.write(stream)


@pytest.fixture
def live_drive_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[_LiveDrivePair]:
    source_config = os.environ.get("DATA_SYNC_LIVE_RCLONE_CONFIG")
    cloud_parent = os.environ.get("DATA_SYNC_LIVE_CLOUD_PARENT")
    if not source_config or not cloud_parent:
        pytest.skip("Set DATA_SYNC_LIVE_RCLONE_CONFIG and DATA_SYNC_LIVE_CLOUD_PARENT")

    parent_root = validate_remote_root(cloud_parent)
    remote_name = parent_root.partition(":")[0]
    remote = f"{remote_name}:"
    for name in tuple(os.environ):
        if name.upper().startswith("RCLONE_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("RCLONE_LOG_LEVEL", "DEBUG")

    # TemporaryDirectory removes the credential copy even when pytest retains tmp_path.
    with TemporaryDirectory(dir=tmp_path) as workdir:
        root = Path(workdir)
        checkout = root / "checkout"
        labdata = root / "LabData"
        settings = checkout / STATE_DIR
        settings.mkdir(parents=True)
        labdata.mkdir()
        config_path = root / "account" / "rclone.conf"
        config_path.parent.mkdir(mode=0o700)
        shutil.copyfile(Path(source_config).expanduser(), config_path)
        config_path.chmod(0o600)
        monkeypatch.setenv("RCLONE_CACHE_DIR", str(root / "cache" / "runtime"))
        binary = rclone.prepare_rclone(root / "cache")
        save_settings(settings, SyncSettings(remote, labdata))

        parent = DriveClient(config_path, parent_root)
        parent_id = parent.resolve_folder(None)
        if parent_id is None:
            pytest.fail("The authorized Drive parent does not exist")
        name = f"data-sync-live-{uuid4().hex}"
        siblings = parent.list_children({parent_id})
        if any(item.name == name for item in (*siblings.items, *siblings.skipped)):
            pytest.fail(f"Refusing to use an existing Drive item named {name}")

        disposable = parent.create_folder(parent_id, name)
        try:
            print(f"Disposable Drive folder: {name} (ID {disposable.id})")
            # Bind by ID rather than path so neither client can create a sibling.
            _bind_config(config_path, remote_name, disposable.id)
            yield _LiveDrivePair(
                checkout,
                labdata,
                DriveClient(config_path, remote),
                disposable.id,
                remote,
                binary,
            )
        finally:
            parent.trash(disposable.id)


# The external Changes feed has no delivery signal; poll it only in this live test.
@pytest.mark.uses_wall_clock
def test_bisync_renames_transfers_and_trashes_on_drive(
    live_drive_pair: _LiveDrivePair,
    capfd: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pair = live_drive_pair
    write_file(pair.labdata, "original/seed.txt", b"unchanged through both renames")
    assert pair.bisync() == 0
    assert _RCLONE_START in capfd.readouterr().err
    folder_id = pair.drive.resolve_folder("original")
    assert folder_id is not None

    (pair.labdata / "original").rename(pair.labdata / "local-rename")
    assert pair.bisync() == 0
    assert _RCLONE_START not in capfd.readouterr().err
    assert pair.drive.resolve_folder("local-rename") == folder_id
    assert pair.drive.resolve_folder("original") is None

    before = (pair.labdata / "local-rename").stat()
    token = pair.drive.start_page_token()
    (result,) = pair.drive.relocate_many(
        [DriveRelocation(folder_id, name="drive-rename")]
    )
    assert result.error is None, result.error
    _wait_for_feed_item(pair, token, "drive-rename", item_id=folder_id)
    assert pair.bisync() == 0
    assert _RCLONE_START not in capfd.readouterr().err
    assert os.path.samestat(before, (pair.labdata / "drive-rename").stat())
    assert not (pair.labdata / "local-rename").exists()

    upload = b"created on this computer"
    download = b"created on Drive"
    outgoing = write_file(pair.labdata, "from-local.txt", upload)
    incoming = write_file(pair.checkout.parent, "drive-source.txt", download)
    token = pair.drive.start_page_token()
    pair.run_rclone("copyto", str(incoming), f"{pair.remote}from-drive.txt")
    _wait_for_feed_item(pair, token, "from-drive.txt")
    assert pair.bisync() == 0
    assert (pair.labdata / "from-drive.txt").read_bytes() == download
    (uploaded,) = [
        item
        for item in pair.drive.list_children({pair.folder_id}).items
        if item.name == outgoing.name
    ]
    assert uploaded.md5 == hashlib.md5(upload, usedforsecurity=False).hexdigest()

    outgoing.unlink()
    assert pair.bisync("--force") == 0
    trashed = json.loads(pair.run_rclone("lsjson", pair.remote, "--drive-trashed-only"))
    assert any(item["ID"] == uploaded.id for item in trashed)
    capfd.readouterr()

    _rename_through_feed(pair, folder_id, monkeypatch)
    assert _RCLONE_START not in capfd.readouterr().err


def _wait_for_feed_item(
    pair: _LiveDrivePair, token: str, name: str, *, item_id: str | None = None
) -> None:
    # Only the live test waits for changes made outside the engine.
    deadline = monotonic() + 120
    while True:
        changes = pair.drive.list_changes(token)
        if any(
            isinstance(item, CloudItem)
            and item.parent_id == pair.folder_id
            and item.name == name
            and (item_id is None or item.id == item_id)
            for item in changes.items.values()
        ):
            return
        remaining = deadline - monotonic()
        if remaining <= 0:
            pytest.fail(
                f"Drive Changes did not show {name!r} in the test folder within 120 seconds"
            )
        token = changes.next_token
        sleep(min(2, remaining))


def _rename_through_feed(
    pair: _LiveDrivePair, folder_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    feed_ids: set[str] = set()
    listed: list[str] = []
    list_changes = DriveClient.list_changes
    list_items = DriveClient.list_items

    # Observe the real metadata boundary: an in-place rename alone cannot
    # distinguish a Changes API read from a full listing.
    def record_changes(client: DriveClient, token: str) -> DriveChanges:
        changes = list_changes(client, token)
        feed_ids.update(changes.items)
        return changes

    def record_listing(client: DriveClient, folder: str) -> CloudListing:
        listed.append(folder)
        return list_items(client, folder)

    before = (pair.labdata / "drive-rename").stat()
    token = pair.drive.start_page_token()
    (result,) = pair.drive.relocate_many(
        [DriveRelocation(folder_id, name="feed-rename")]
    )
    assert result.error is None, result.error
    _wait_for_feed_item(pair, token, "feed-rename", item_id=folder_id)
    with monkeypatch.context() as patch:
        patch.setattr(DriveClient, "list_changes", record_changes)
        patch.setattr(DriveClient, "list_items", record_listing)
        assert pair.bisync() == 0

    assert folder_id in feed_ids
    assert listed == []
    assert os.path.samestat(before, (pair.labdata / "feed-rename").stat())
    assert not (pair.labdata / "drive-rename").exists()
