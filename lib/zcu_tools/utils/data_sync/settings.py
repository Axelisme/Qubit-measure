"""Non-secret checkout settings for the data trees synchronized by rclone."""

from __future__ import annotations

import json
import os.path
import tempfile
from dataclasses import dataclass
from pathlib import Path

from zcu_tools.utils import atomic_replace

DATA_DIRS = ("result", "Database")
_DATA_DIRS_FOLDED = frozenset(name.casefold() for name in DATA_DIRS)


def is_data_dir(segment: str) -> bool:
    """Identify a reserved data directory name, including case aliases."""
    return segment.casefold() in _DATA_DIRS_FOLDED


@dataclass(frozen=True)
class SyncSettings:
    """Validated selection saved by setup; does not contain account credentials."""

    remote_root: str  # Named rclone remote and optional relative root, e.g. lab:data.
    labdata: Path  # Absolute root shared by all local prefixes.

    def remote_path(self, prefix: str | None) -> str:
        """Return the cloud root or append a validated relative prefix to it."""
        if prefix is None:
            return self.remote_root
        _, _, folder = self.remote_root.partition(":")
        sep = "/" if folder else ""
        return f"{self.remote_root}{sep}{prefix}"


def validate_remote_root(value: str) -> str:
    """Accept a named remote plus optional relative folder, never a local path."""
    name, separator, folder = value.partition(":")
    if (
        not separator
        or len(name) < 2
        or name.startswith("-")
        or any(char in name for char in "/\\,\r\n\x00")
    ):
        raise ValueError("Expected a named rclone remote, e.g. lab:measurements.")
    if folder.startswith("/") or any(char in folder for char in "\\\r\n\x00"):
        raise ValueError("A cloud root must be a named remote with a relative path.")
    if any(part in (".", "..") for part in folder.split("/")):
        raise ValueError("Cloud root cannot contain traversal components.")
    return name + ":" + folder.rstrip("/")


def validate_prefix(value: str) -> str:
    """Return a safe slash-separated prefix or raise ValueError for an invalid one."""
    if any(
        not _is_folder_name(part) or _protected_name(part) for part in value.split("/")
    ):
        raise ValueError(
            f"Invalid prefix: {value!r}; use an unprotected relative directory."
        )
    return value


def _protected_name(name: str) -> bool:
    folded = name.casefold()
    return folded == ".data-sync" or folded.endswith(".lock")


def physical_labdata(checkout: Path, root: Path) -> Path:
    """Return the physical path to an existing LabData directory.

    Raise if the path is unavailable or overlaps the checkout itself, its
    ancestors, or the checkout's data and state locations.
    """
    physical = root.resolve()
    if not physical.is_dir():
        raise ValueError(f"LabData root must be an existing directory: {root}")
    reserved = [checkout / name for name in (*DATA_DIRS, ".data-sync")]
    if _within_tree(checkout, physical) or any(
        root.absolute().is_relative_to(location) or _within_tree(physical, location)
        for location in reserved
    ):
        raise ValueError(
            f"LabData root overlaps checkout, its data or its state: {root}"
        )
    return physical


def _within_tree(path: Path, tree: Path) -> bool:
    # Compare physical directories, including alternate casing on macOS.
    try:
        identity = tree.stat()
    except OSError:
        # A missing, broken, or inaccessible checkout link is not a precondition.
        return False
    return any(
        os.path.samestat(identity, ancestor.stat())
        for ancestor in (path, *path.parents)
    )


def local_scope(checkout: Path, labdata: Path, prefix: str | None) -> Path:
    """Select the saved physical LabData root or a relative subdirectory.

    Raise for an unavailable or moved root, an unsafe prefix, or an existing
    prefix component that is not a physical directory.
    """
    root = physical_labdata(checkout, labdata)
    if root != labdata:
        raise ValueError(f"LabData root is no longer physical: {labdata}")
    if prefix is None:
        return root
    scope = root
    for part in validate_prefix(prefix).split("/"):
        scope /= part
        if scope.is_symlink() or scope.is_junction():
            raise ValueError(f"LabData prefix contains a link: {scope}")
        if scope.exists() and not scope.is_dir():
            raise ValueError(f"LabData prefix is not a directory: {scope}")
    return scope


def _is_folder_name(value: str) -> bool:
    return (
        bool(value)
        and value not in (".", "..")
        and not value.startswith("-")
        and not value.endswith((".", " "))
        and not any(char in value for char in '/\\:*?"<>|\r\n\x00')
    )


def load_settings(settings_dir: Path) -> SyncSettings | None:
    """Read sync.json from settings_dir; return None only if it does not exist."""
    path = settings_dir / "sync.json"
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        return _decode_settings(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid sync settings: {path}; run setup again. {exc}"
        ) from exc


def _decode_settings(raw: str) -> SyncSettings:
    value: object = json.loads(raw)
    if (
        not isinstance(value, dict)
        or set(value) != {"version", "remote_root", "labdata"}
        or type(value["version"]) is not int
        or value["version"] != 3
        or not isinstance(value["remote_root"], str)
        or not isinstance(value["labdata"], str)
    ):
        raise ValueError("Expected version 3 with remote_root and labdata.")
    labdata = Path(value["labdata"])
    if not labdata.is_absolute():
        raise ValueError("Saved labdata must be an absolute path.")
    return SyncSettings(validate_remote_root(value["remote_root"]), labdata)


def save_settings(settings_dir: Path, selection: SyncSettings) -> None:
    """Atomically replace sync.json in an existing directory with validated settings."""
    value = {
        "version": 3,
        "remote_root": selection.remote_root,
        "labdata": str(selection.labdata),
    }
    with tempfile.TemporaryDirectory(dir=settings_dir) as staging:
        temporary = Path(staging) / "sync.json"
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        temporary.chmod(0o600)
        atomic_replace(temporary, settings_dir / "sync.json")
