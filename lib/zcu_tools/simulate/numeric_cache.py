"""Persistent, disposable storage for deterministic simulation results."""

import os
import sqlite3
import stat
import sys
import time
import warnings
from contextlib import closing
from hashlib import sha256
from pathlib import Path

from ._cache_root import user_cache_root
from ._windows_cache import require_local_acl_volume, require_private_acl

# Shared by all owner namespaces in one database; excludes SQLite overhead.
CAPACITY_BYTES = 1024**3
_IDLE_DAYS = 30
_MAX_PAYLOAD = 16 * 1024**2


def _require_bytes(value: object, name: str) -> None:
    if not isinstance(value, bytes):
        raise TypeError(f"{name} must be immutable bytes")


def _digest(*parts: bytes) -> bytes:
    result = sha256()
    for part in parts:
        result.update(len(part).to_bytes(8, "big"))
        result.update(part)
    return result.digest()


def _warn(error: OSError | sqlite3.Error) -> None:
    # One call site and no per-key data: the default filter reports each cause once.
    warnings.warn(f"Numeric cache unavailable: {error}", RuntimeWarning, stacklevel=1)


def _utc_day() -> int:
    return time.time_ns() // 86_400_000_000_000


def _is_windows_redirect(info: os.stat_result) -> bool:
    return bool(
        sys.platform == "win32"
        and info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _check_directory(directory: Path, *, private: bool) -> None:
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or _is_windows_redirect(info):
        raise PermissionError("cache directory must not be redirected")
    forbidden = 0o077 if private else 0o022
    if os.name == "posix" and (info.st_uid != os.geteuid() or info.st_mode & forbidden):
        raise PermissionError("cache directory has unsafe ownership or permissions")
    if sys.platform == "win32":
        require_private_acl(directory)


def _check_existing_file(path: Path) -> None:
    try:
        info = path.lstat()
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or _is_windows_redirect(info)
        ):
            raise PermissionError(
                "cache database files must be regular files without links"
            )
        if os.name == "posix" and (info.st_uid != os.geteuid() or info.st_mode & 0o022):
            raise PermissionError("cache database has unsafe ownership or permissions")
        if sys.platform == "win32":
            require_private_acl(path)
    except FileNotFoundError:
        pass  # SQLite creates missing files inside the private directory.


def _connect(path: Path) -> sqlite3.Connection:
    root = path.parent.parent
    if not root.is_absolute() or root.anchor.startswith(("//", "\\\\")):
        raise PermissionError("cache root must be a local absolute path")
    if sys.platform == "win32":
        require_local_acl_volume(root)
        if root.resolve() != root:
            raise PermissionError("Windows cache root must not follow redirects")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    _check_directory(root, private=False)
    path.parent.mkdir(mode=0o700, exist_ok=True)
    _check_directory(path.parent, private=True)
    _check_existing_file(path)
    if sys.platform == "win32":
        for suffix in ("-journal", "-wal", "-shm"):
            _check_existing_file(path.with_name(path.name + suffix))
    return sqlite3.connect(path, timeout=0.020)


def _lookup(
    db: sqlite3.Connection, identity: bytes, today: int
) -> tuple[bytes | None, int | None]:
    """Return the verified snapshot and the publication id needing renewal, if any."""
    row = db.execute(
        "SELECT id, used_day, payload, checksum FROM entries "
        "WHERE identity = ? AND typeof(used_day) = 'integer' AND used_day > ? "
        "AND typeof(payload) = 'blob' AND length(payload) <= ? "
        "AND typeof(checksum) = 'blob' AND length(checksum) = 32",
        (identity, today - _IDLE_DAYS, _MAX_PAYLOAD),
    ).fetchone()
    if row is None:
        return None, None
    publication, used_day, payload, checksum = row
    if _digest(identity, payload) != checksum:
        return None, None
    return payload, publication if used_day < today else None


def _maintain(db: sqlite3.Connection, today: int, renew: int | None) -> None:
    expired = db.execute(
        "SELECT 1 FROM entries WHERE used_day <= ? LIMIT 1", (today - _IDLE_DAYS,)
    ).fetchone()
    if expired is None and renew is None:
        return
    with db:
        if expired is not None:
            db.execute("DELETE FROM entries WHERE used_day <= ?", (today - _IDLE_DAYS,))
        if renew is not None:
            # A replacement always has a fresh id, even after deleting the last row.
            db.execute(
                "UPDATE entries SET used_day = ? WHERE id = ? AND used_day < ?",
                (today, renew, today),
            )


def _trim(db: sqlite3.Connection) -> None:
    # The idle index covers the sum, so we need not scan the payloads.
    total = db.execute("SELECT coalesce(sum(size), 0) FROM entries").fetchone()[0]
    if total <= CAPACITY_BYTES:
        return
    for publication, size in db.execute("SELECT id, size FROM entries ORDER BY id"):
        total -= size
        if total <= CAPACITY_BYTES:
            db.execute("DELETE FROM entries WHERE id <= ?", (publication,))
            return


class NumericCache:
    """Share opaque bytes under a stable owner name and positive semantic version.

    Pass the exact canonical bytes of all inputs as the key. Bump the version
    when either the numerical meaning or the payload format changes. Owners
    must still validate decoded values and be able to rebuild any missing entry.
    Construction captures ZCU_TOOLS_CACHE_DIR and ZCU_TOOLS_SIM_CACHE. Setting
    the latter to "off" bypasses disk storage for this instance. ValueError
    indicates an empty owner, a nonpositive or non-integer version, a relative
    or empty root override, or a switch other than "on" (default) or "off".
    A write or a successful read renews only that entry. A difference of 30 UTC
    dates expires it before lookup, even if the database still has room.
    Non-bytes keys or payloads raise TypeError even when storage is off.
    All owners and versions share a 1 GiB payload budget. After expiration,
    excess entries are evicted in publication order, not access order.

    Use a trusted local user cache root. Its simulation directory must be
    private; links and unsafe permissions bypass storage rather than being fixed.
    Storage is best effort. A lock timeout (20 ms), filesystem failure or
    database error emits a RuntimeWarning and skips the failed operation.
    Failed cleanup or renewal does not invalidate an already verified read.
    """

    def __init__(self, owner: str, *, version: int) -> None:
        if type(owner) is not str or not owner:
            raise ValueError("owner must be a non-empty string")
        if type(version) is not int or version < 1:
            raise ValueError("version must be a positive integer")
        setting = os.environ.get("ZCU_TOOLS_SIM_CACHE", "on")
        if setting not in ("on", "off"):
            raise ValueError("ZCU_TOOLS_SIM_CACHE must be on or off")
        root = user_cache_root()
        self._namespace = _digest(b"1", owner.encode(), str(version).encode())
        self._path = (
            root / "simulation" / "numerics.sqlite3" if setting == "on" else None
        )

    def get(self, key: bytes) -> bytes | None:
        """Return bytes verified against this exact key, or None if absent or damaged."""
        _require_bytes(key, "key")
        if self._path is None:
            return None
        payload = None
        try:
            if not self._path.exists():
                return None
            with closing(_connect(self._path)) as db:
                today = _utc_day()
                payload, renew = _lookup(db, _digest(self._namespace, key), today)
                _maintain(db, today, renew)
        except (OSError, sqlite3.Error) as error:
            _warn(error)
        return payload

    def put(self, key: bytes, payload: bytes) -> None:
        """Replace the key atomically with a complete payload; skip values over 16 MiB."""
        _require_bytes(key, "key")
        _require_bytes(payload, "payload")
        if self._path is None or len(payload) > _MAX_PAYLOAD:
            return
        identity = _digest(self._namespace, key)
        checksum = _digest(identity, payload)
        try:
            with closing(_connect(self._path)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                today = _utc_day()
                db.execute(
                    "CREATE TABLE IF NOT EXISTS entries ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, identity BLOB UNIQUE NOT NULL, "
                    "used_day INTEGER NOT NULL, checksum BLOB NOT NULL, "
                    "size INTEGER NOT NULL, payload BLOB NOT NULL CHECK (length(payload) = size))"
                )
                db.execute(
                    "CREATE INDEX IF NOT EXISTS idle ON entries (used_day, size)"
                )
                db.execute(
                    "DELETE FROM entries WHERE used_day <= ?", (today - _IDLE_DAYS,)
                )
                db.execute(
                    "INSERT OR REPLACE INTO entries (identity, used_day, checksum, size, payload) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (identity, today, checksum, len(payload), payload),
                )
                _trim(db)
        except (OSError, sqlite3.Error) as error:
            _warn(error)
