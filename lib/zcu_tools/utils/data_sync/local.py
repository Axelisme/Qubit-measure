"""Scan the selected subtree without following local links."""

import hashlib
import os
import stat
from dataclasses import dataclass
from pathlib import Path

from .settings import is_link_entry, is_protected_name, validate_prefix


@dataclass(frozen=True)
class LocalItem:
    """A regular file or physical directory in LabData."""

    path: str  # Slash-separated path relative to LabData.
    is_dir: bool  # True for a directory, False for a regular file.
    inode: tuple[int, int]  # (st_dev, st_ino), stable across same-volume renames.
    size: int  # Bytes as reported by stat; not compared for directories.
    mtime_ms: int  # Modification time in Unix epoch milliseconds.


@dataclass(frozen=True)
class LocalScan:
    """Descendants of a selected directory; paths are relative to LabData."""

    root: Path  # Physical LabData root; files may be opened here to compare MD5.
    items: dict[str, LocalItem]  # Regular files and physical directories by path.
    ignored: frozenset[str]  # Links and special entries that must not be replaced.


def scan_local(root: Path, prefix: str | None) -> LocalScan:
    """Scan an absolute, physical LabData root or its validated relative prefix.

    None selects the root. A missing prefix has no descendants. Exclude
    .data-sync and *.lock in any case. Never follow links or junctions. Raise
    ValueError for an unsafe prefix or linked/non-directory scope component,
    and OSError for an unreadable root or entry.
    """
    root_entry = root.lstat()
    if not stat.S_ISDIR(root_entry.st_mode) or is_link_entry(root_entry):
        raise ValueError(f"Expected a physical LabData directory: {root}")
    scope = root
    items: dict[str, LocalItem] = {}
    ignored: set[str] = set()
    if prefix is not None:
        for part in validate_prefix(prefix).split("/"):
            scope /= part
            try:
                entry = scope.lstat()
            except FileNotFoundError:
                return LocalScan(root, {}, frozenset())
            if is_link_entry(entry):
                raise ValueError(f"LabData prefix contains a link: {scope}")
            if not stat.S_ISDIR(entry.st_mode):
                raise ValueError(f"LabData prefix is not a directory: {scope}")
    pending = [(scope, prefix or "")]
    while pending:
        directory, relative = pending.pop()
        with os.scandir(directory) as entries:
            for child in entries:
                if is_protected_name(child.name):
                    continue
                path = f"{relative}/{child.name}" if relative else child.name
                info = child.stat(follow_symlinks=False)
                is_dir = stat.S_ISDIR(info.st_mode)
                if is_link_entry(info) or not (is_dir or stat.S_ISREG(info.st_mode)):
                    ignored.add(path)
                    continue
                items[path] = LocalItem(
                    path,
                    is_dir,
                    (info.st_dev, info.st_ino),
                    info.st_size,
                    info.st_mtime_ns // 1_000_000,
                )
                if is_dir:
                    pending.append((directory / child.name, path))
    return LocalScan(root, items, frozenset(ignored))


def read_md5(root: Path, item: LocalItem) -> str:
    """Hash an unchanged scanned file relative to its physical LabData root.

    Raise OSError if the entry cannot be read or its identity, kind or recorded
    metadata changed since scanning. Do not read a replacement link's contents.
    """
    path = root / item.path
    if is_link_entry(path.lstat()):
        raise OSError(f"Cannot hash a link: {path}")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    with os.fdopen(os.open(path, flags), "rb") as stream:
        entry = os.fstat(stream.fileno())
        if (
            item.is_dir
            or not stat.S_ISREG(entry.st_mode)
            or (entry.st_dev, entry.st_ino) != item.inode
            or entry.st_size != item.size
            or entry.st_mtime_ns // 1_000_000 != item.mtime_ms
        ):
            raise OSError(f"File changed since scanning: {path}")
        digest = hashlib.file_digest(stream, lambda: hashlib.md5(usedforsecurity=False))
        end = os.fstat(stream.fileno())
        if (entry.st_size, entry.st_mtime_ns) != (end.st_size, end.st_mtime_ns):
            raise OSError(f"File changed while hashing: {path}")
    return digest.hexdigest()
