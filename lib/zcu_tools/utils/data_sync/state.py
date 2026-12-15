"""Store the last synchronized metadata for a local and cloud root pair."""

import hashlib
import json
import math
import os
import platform
import sqlite3
from collections.abc import Generator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from string import hexdigits

from .drive import CloudItem, SkippedCloudItem
from .local import LocalItem
from .settings import is_protected_name, validate_prefix

_SCHEMA = """
CREATE TABLE IF NOT EXISTS synchronized (
    path TEXT PRIMARY KEY,
    is_dir INTEGER NOT NULL,
    device TEXT NOT NULL,
    inode TEXT NOT NULL,
    cloud_id TEXT NOT NULL,
    size INTEGER,
    mtime_ms INTEGER,
    md5 TEXT
) WITHOUT ROWID
"""


_INDEX_SCHEMA = """
CREATE TABLE IF NOT EXISTS cloud_index (
    id TEXT PRIMARY KEY,
    parent_id TEXT NOT NULL,
    name TEXT NOT NULL,
    is_dir INTEGER NOT NULL,
    size INTEGER,
    mtime_ms INTEGER,
    md5 TEXT,
    skipped_mime TEXT
) WITHOUT ROWID
"""
_UPSERT_CLOUD_ITEM = (
    "INSERT OR REPLACE INTO cloud_index VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
)
_CURSOR_SCHEMA = """
CREATE TABLE IF NOT EXISTS cloud_cursor (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    page_token TEXT NOT NULL,
    listed_at REAL NOT NULL
)
"""


@dataclass(frozen=True)
class CloudIndex:
    """Live Drive descendants from the saved Changes cursor and committed writes."""

    items: Mapping[
        str, CloudItem | SkippedCloudItem
    ]  # By Drive ID; does not include the root.
    page_token: str  # Opaque cursor from which to read the next change batch.
    listed_at: float  # Unix seconds when the last full listing began.


@dataclass(frozen=True)
class StateEntry:
    """Last synchronized metadata for one item."""

    path: str  # Slash-separated path relative to both roots.
    is_dir: bool  # True for a directory, False for a file.
    inode: tuple[int, int]  # Local (st_dev, st_ino).
    cloud_id: str  # Stable Drive ID at the last successful synchronization.
    size: int | None  # Common byte count for a file; None for a directory.
    mtime_ms: (
        int | None
    )  # Common Unix epoch milliseconds for a file; None for a directory.
    md5: str | None  # Synchronized content hash if known; None otherwise.


@dataclass(frozen=True)
class StateChanges:
    """State delta for items known to be synchronized or absent on both sides."""

    upsert: tuple[StateEntry, ...] = ()  # Insert or replace these records.
    remove: tuple[str, ...] = ()  # Drop these former paths before inserting.


def synchronized_entry(local: LocalItem, cloud: CloudItem) -> StateEntry:
    """Build a baseline row from a verified synchronized local/Drive pair.

    Use local.path (relative to the roots) and the current identities on both
    sides. The caller confirms that both entries name the same path and have
    equal content; the file's local time should be aligned to Drive if known.
    Raise ValueError for unequal kinds or unequal known file sizes.
    """
    if local.is_dir != cloud.is_dir or (
        not local.is_dir and cloud.size is not None and local.size != cloud.size
    ):
        raise ValueError(f"Items are not synchronized at {local.path!r}")
    size = None if local.is_dir else local.size
    mtime = (
        None
        if local.is_dir
        else (local.mtime_ms if cloud.mtime_ms is None else cloud.mtime_ms)
    )
    return StateEntry(
        local.path,
        local.is_dir,
        local.inode,
        cloud.id,
        size,
        mtime,
        None if local.is_dir else cloud.md5,
    )


def user_state_directory() -> Path:
    """Return the default per-user bisync state directory without creating it."""
    home = Path.home()
    match platform.system():
        case "Windows":
            root = Path(os.environ.get("LOCALAPPDATA") or home / "AppData/Local")
        case "Darwin":
            root = home / "Library/Application Support"
        case _:
            root = Path(os.environ.get("XDG_STATE_HOME") or home / ".local/state")
    return root / "qubit-measure/result-transfer/bisync-state"


class StateStore:
    """Store a PATH-scoped baseline and a whole-Drive-root index for a pair of roots."""

    def __init__(self, state_dir: Path, labdata: Path, cloud_root_id: str) -> None:
        """Use the state directory, physical LabData root and ID of the full Drive root.

        Always pass the full roots, even for a scoped run. Construction does not
        touch the filesystem. Raise ValueError for a relative LabData or empty ID.
        """
        if not labdata.is_absolute() or not cloud_root_id:
            raise ValueError(
                "State requires an absolute LabData and full Drive root ID"
            )
        key = json.dumps((str(labdata), cloud_root_id)).encode()
        self._path = state_dir.absolute() / (
            hashlib.sha256(key).hexdigest() + ".sqlite3"
        )

    @contextmanager
    def _read_database(self) -> Generator[sqlite3.Connection | None]:
        try:
            try:
                self._path.lstat()
            except FileNotFoundError:
                yield None
                return
            with closing(
                sqlite3.connect(self._path.as_uri() + "?mode=ro", uri=True)
            ) as db:
                yield db
        except (OSError, sqlite3.Error, ValueError) as error:
            raise RuntimeError(
                f"Cannot read bisync state file {self._path}: {error}. "
                "Deleting it restarts first-run adoption; previously deleted files "
                "can be copied back from the other side."
            ) from error

    def read_cloud_index(self) -> CloudIndex | None:
        """Read the full index and cursor together, without modifying state.

        Return None if either is missing. An initialized empty index is valid.
        Raise RuntimeError naming the state file if it cannot be read.
        """
        with self._read_database() as db:
            if db is None:
                return None
            db.execute("BEGIN")
            tables = db.execute(
                "SELECT name FROM sqlite_schema WHERE type = 'table'"
                " AND name IN ('cloud_index', 'cloud_cursor')"
            ).fetchall()
            if len(tables) != 2:
                return None
            cursor = db.execute(
                "SELECT singleton, page_token, listed_at FROM cloud_cursor"
            )
            row = cursor.fetchone()
            if row is None:
                return None
            singleton, token, listed_at = row
            if (
                type(singleton) is not int
                or singleton != 1
                or cursor.fetchone() is not None
            ):
                raise ValueError("Invalid state field cloud_cursor.singleton")
            if not isinstance(listed_at, (int, float)) or not (
                math.isfinite(listed_at) and listed_at >= 0
            ):
                raise ValueError("Invalid state field cloud_cursor.listed_at")
            page_token = _text(token, "page_token")
            rows = db.execute(
                "SELECT id, parent_id, name, is_dir, size, mtime_ms, md5, skipped_mime"
                " FROM cloud_index"
            )
            return CloudIndex(
                {item.id: item for item in map(_read_cloud_item, rows)},
                page_token,
                listed_at,
            )

    def write_cloud_index(self, index: CloudIndex, previous: CloudIndex | None) -> None:
        """Commit an index and its resume token in one SQLite transaction.

        Supply the previous index read from this store to write only changed
        rows. Pass None to replace the entire index. The baseline is untouched.
        Filesystem and SQLite failures propagate without committing partial data.
        """
        if index == previous:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self._path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(_SCHEMA)
            db.execute(_INDEX_SCHEMA)
            db.execute(_CURSOR_SCHEMA)
            _write_cloud_items(db, index, previous)
            db.execute(
                "INSERT OR REPLACE INTO cloud_cursor VALUES (1, ?, ?)",
                (index.page_token, index.listed_at),
            )

    def read(self, prefix: str | None) -> dict[str, StateEntry]:
        """Read all rows for None, or strictly beneath a validated prefix.

        An uninitialized store returns an empty mapping without creating any
        files. Invalid prefixes raise ValueError. Raise RuntimeError naming the
        state file if it cannot be read.
        """
        where = ""
        parameters: tuple[str, ...] = ()
        if prefix is not None:
            validate_prefix(prefix)
            # Under BINARY ordering, "/" and "0" are adjacent.
            where = " WHERE path >= ? AND path < ?"
            parameters = (prefix + "/", prefix + "0")
        with self._read_database() as db:
            if db is None:
                return {}
            rows = db.execute(
                "SELECT path, is_dir, device, inode, cloud_id, size, mtime_ms, md5"
                " FROM synchronized" + where,
                parameters,
            )
            return {entry.path: entry for entry in map(_read_state_entry, rows)}

    def update(
        self,
        prefix: str | None,
        changes: StateChanges,
        *,
        cloud_changes: Mapping[str, CloudItem | SkippedCloudItem | None] | None = None,
    ) -> None:
        """Commit confirmed baseline paths and their batch's Drive changes together.

        None selects all baseline paths. A path outside the scope (including
        the scope directory itself) raises ValueError before any write. Supply
        cloud_changes by Drive ID: current metadata to upsert, None to remove.
        These writes affect the initialized whole-root index, not its cursor.
        They cover writes Drive may not have reported in the feed yet.
        Unmentioned rows stay unchanged. OS and SQLite errors propagate.
        """
        if prefix is not None:
            validate_prefix(prefix)
        for path in (*changes.remove, *(item.path for item in changes.upsert)):
            _validate_state_path(path)
            if prefix is not None and not path.startswith(prefix + "/"):
                raise ValueError(f"State path outside scope: {path!r}")
        if not (changes.upsert or changes.remove or cloud_changes):
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self._path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(_SCHEMA)
            if cloud_changes:
                db.executemany(
                    "DELETE FROM cloud_index WHERE id = ?",
                    (
                        (item_id,)
                        for item_id, item in cloud_changes.items()
                        if item is None
                    ),
                )
                db.executemany(
                    _UPSERT_CLOUD_ITEM,
                    (
                        _cloud_row(item)
                        for item in cloud_changes.values()
                        if item is not None
                    ),
                )
            db.executemany(
                "DELETE FROM synchronized WHERE path = ?",
                ((path,) for path in changes.remove),
            )
            db.executemany(
                "INSERT OR REPLACE INTO synchronized VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    (
                        item.path,
                        item.is_dir,
                        str(item.inode[0]),
                        str(item.inode[1]),
                        item.cloud_id,
                        item.size,
                        item.mtime_ms,
                        item.md5,
                    )
                    for item in changes.upsert
                ),
            )


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"Invalid state field {field}: expected nonempty text")
    return value


def _directory_flag(value: object) -> bool:
    if not isinstance(value, int) or value not in (0, 1):
        raise ValueError("Invalid state field is_dir: expected 0 or 1")
    return value == 1


def _identity(value: object, field: str) -> int:
    text = _text(value, field)
    if not text.isascii() or not text.isdecimal():
        raise ValueError(f"Invalid state field {field}: expected unsigned decimal text")
    return int(text)


def _file_metadata(
    size: object, mtime: object, md5: object
) -> tuple[int | None, int | None, str | None]:
    if size is not None and (not isinstance(size, int) or size < 0):
        raise ValueError("Invalid state field size: expected a nonnegative byte count")
    if mtime is not None and not isinstance(mtime, int):
        raise ValueError("Invalid state field mtime_ms: expected integer milliseconds")
    if md5 is not None and (
        not isinstance(md5, str)
        or len(md5) != 32
        or any(c not in hexdigits for c in md5)
    ):
        raise ValueError("Invalid state field md5: expected a hexadecimal MD5 digest")
    return size, mtime, md5


def _validate_state_path(path: str) -> None:
    if any(
        part in ("", ".", "..") or "\x00" in part or is_protected_name(part)
        for part in path.split("/")
    ):
        raise ValueError(f"Invalid state path: {path!r}")


def _read_state_entry(row: tuple[object, ...]) -> StateEntry:
    path, flag, device, inode, cloud_id, size, mtime, md5 = row
    path = _text(path, "path")
    _validate_state_path(path)
    is_dir = _directory_flag(flag)
    size, mtime, md5 = _file_metadata(size, mtime, md5)
    if is_dir:
        if (size, mtime, md5) != (None, None, None):
            raise ValueError("Synchronized directory has file metadata")
    elif size is None or mtime is None:
        raise ValueError("Synchronized file has no size or modification time")
    return StateEntry(
        path,
        is_dir,
        (_identity(device, "device"), _identity(inode, "inode")),
        _text(cloud_id, "cloud_id"),
        size,
        mtime,
        md5,
    )


def _read_cloud_item(row: tuple[object, ...]) -> CloudItem | SkippedCloudItem:
    item_id, parent_id, name, flag, size, mtime, md5, mime = row
    item_id = _text(item_id, "id")
    name = _text(name, "name")  # Keep names that must be reported as skipped.
    parent_id = _text(parent_id, "parent_id")
    is_dir = _directory_flag(flag)
    size, mtime, md5 = _file_metadata(size, mtime, md5)
    if mime is None:
        return CloudItem(item_id, name, parent_id, is_dir, size, md5, mtime)
    if is_dir or (size, mtime, md5) != (None, None, None):
        raise ValueError("Skipped Drive item has directory or file metadata")
    return SkippedCloudItem(item_id, name, parent_id, _text(mime, "skipped_mime"))


def _cloud_row(item: CloudItem | SkippedCloudItem) -> tuple[object, ...]:
    identity = (item.id, item.parent_id, item.name)
    if isinstance(item, SkippedCloudItem):
        return (*identity, False, None, None, None, item.mime_type)
    return (*identity, item.is_dir, item.size, item.mtime_ms, item.md5, None)


def _write_cloud_items(
    db: sqlite3.Connection, index: CloudIndex, previous: CloudIndex | None
) -> None:
    if previous is None:
        db.execute("DELETE FROM cloud_index")
        changed = index.items.values()
    elif index.items is previous.items:
        return
    else:
        db.executemany(
            "DELETE FROM cloud_index WHERE id = ?",
            ((item_id,) for item_id in previous.items.keys() - index.items.keys()),
        )
        changed = (
            item for item in index.items.values() if item != previous.items.get(item.id)
        )
    db.executemany(_UPSERT_CLOUD_ITEM, map(_cloud_row, changed))
