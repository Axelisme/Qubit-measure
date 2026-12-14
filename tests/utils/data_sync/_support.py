import hashlib
import os
from pathlib import Path

from zcu_tools.utils.data_sync.cli import main
from zcu_tools.utils.data_sync.drive import (
    CloudItem,
    CloudListing,
    DriveChanges,
    DriveRelocation,
    DriveWriteResult,
    InvalidPageToken,
)


class AliasDrive:
    """Expose Drive metadata on the same files that rclone transfers through the alias."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.outside = root.parent / "outside-drive-root"
        self.trash_dir = root.parent / "trash"
        self.tree_reads: list[str] = []
        self.change_reads: list[str] = []
        self._snapshots: dict[str, dict[str, CloudItem]] = {}
        self._sequence = 0
        self._held_feed: tuple[dict[str, CloudItem], set[str]] | None = None

    def _snapshot(self) -> tuple[dict[str, CloudItem], set[str]]:
        trashed = {item.id: item for item in map(self._item, self.trash_dir.rglob("*"))}
        live = {
            item.id: item
            for folder in (self.root, self.outside)
            for item in map(self._item, folder.rglob("*"))
        }
        return live | trashed, set(trashed)

    def hold_changes(self) -> None:
        """Freeze feed visibility, without affecting live Drive operations."""
        self._held_feed = self._snapshot()

    def release_changes(self) -> None:
        """Make the withheld metadata visible at the next feed read."""
        self._held_feed = None

    def _feed_snapshot(self) -> tuple[dict[str, CloudItem], set[str]]:
        return self._snapshot() if self._held_feed is None else self._held_feed

    def _record(self, items: dict[str, CloudItem]) -> str:
        self._sequence += 1
        token = str(self._sequence)
        self._snapshots[token] = items
        return token

    def start_page_token(self) -> str:
        items, _ = self._feed_snapshot()
        return self._record(items)

    def list_changes(self, page_token: str) -> DriveChanges:
        self.change_reads.append(page_token)
        if page_token not in self._snapshots:
            raise InvalidPageToken("Fake Drive rejected the page token.")
        before = self._snapshots[page_token]
        now, trashed = self._feed_snapshot()
        # Only metadata changes generate a record, not a rename's inherited paths.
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
        results: list[DriveWriteResult] = []
        for change in changes:
            path = self._path(change.item_id)
            parent = (
                self._path(change.new_parent_id)
                if change.new_parent_id
                else path.parent
            )
            destination = parent / (change.name or path.name)
            os.rename(path, destination)
            results.append(
                DriveWriteResult(change.item_id, None, self._item(destination))
            )
        return tuple(results)


def invoke(checkout: Path, *args: str) -> int:
    return main(
        [
            "--config-dir",
            str(checkout.parent / "account"),
            "--cache-dir",
            str(checkout.parent / "cache"),
            *args,
        ],
        checkout=checkout,
    )


def write_file(root: Path, relative: str, content: bytes) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path
