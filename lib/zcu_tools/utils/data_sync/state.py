"""Store the last synchronized metadata for a local and cloud root pair."""

import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from .drive import CloudItem
from .local import LocalItem
from .settings import validate_prefix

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


class StateStore:
    """Scope one synchronization baseline to an independent pair of roots."""

    def __init__(self, cache_dir: Path, labdata: Path, cloud_root_id: str) -> None:
        """Use the tool cache, physical LabData root and ID of the full Drive root.

        Always pass the full roots, even for a scoped run. Construction does not
        touch the cache. Raise ValueError for a relative LabData or empty ID.
        """
        if not labdata.is_absolute() or not cloud_root_id:
            raise ValueError(
                "State requires an absolute LabData and full Drive root ID"
            )
        key = json.dumps((str(labdata), cloud_root_id)).encode()
        self._path = (
            cache_dir.absolute()
            / "bisync-state"
            / (hashlib.sha256(key).hexdigest() + ".sqlite3")
        )

    def read(self, prefix: str | None) -> dict[str, StateEntry]:
        """Read all rows for None, or strictly beneath a validated prefix.

        An uninitialized store returns an empty mapping without creating any
        files. Invalid prefixes and filesystem/SQLite failures propagate.
        """
        where = ""
        parameters: tuple[str, ...] = ()
        if prefix is not None:
            validate_prefix(prefix)
            # Under BINARY ordering, "/" and "0" are adjacent.
            where = " WHERE path >= ? AND path < ?"
            parameters = (prefix + "/", prefix + "0")
        if not self._path.exists():
            return {}
        with closing(sqlite3.connect(self._path.as_uri() + "?mode=ro", uri=True)) as db:
            rows = db.execute(
                "SELECT path, is_dir, device, inode, cloud_id, size, mtime_ms, md5"
                " FROM synchronized" + where,
                parameters,
            )
            return {
                path: StateEntry(
                    path,
                    bool(is_dir),
                    (int(device), int(inode)),
                    cloud_id,
                    size,
                    mtime,
                    md5,
                )
                for path, is_dir, device, inode, cloud_id, size, mtime, md5 in rows
            }

    def update(self, prefix: str | None, changes: StateChanges) -> None:
        """Atomically remove and upsert confirmed paths within the selected scope.

        Unmentioned rows stay unchanged, including conflicts and failed work.
        None selects all paths. A path outside the scope (or the scope directory
        itself) raises ValueError before any write. OS and SQLite errors propagate.
        """
        if prefix is not None:
            validate_prefix(prefix)
        for path in (*changes.remove, *(item.path for item in changes.upsert)):
            if any(part in ("", ".", "..") for part in path.split("/")):
                raise ValueError(f"Invalid state path: {path!r}")
            if prefix is not None and not path.startswith(prefix + "/"):
                raise ValueError(f"State path outside scope: {path!r}")
        if not (changes.upsert or changes.remove):
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self._path)) as db, db:
            db.execute(_SCHEMA)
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
