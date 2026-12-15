"""Non-secret checkout settings for the data trees synchronized by rclone."""

from __future__ import annotations

import json
import os.path
import stat
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from zcu_tools.utils import atomic_replace

DATA_DIRS = ("result", "Database")
STATE_DIR = ".data-sync"
_LOCK_SUFFIX = ".lock"
TRANSFER_FILTERS = tuple(
    f"- {pattern}{suffix}"
    for pattern in (STATE_DIR, f"*{_LOCK_SUFFIX}")
    for suffix in ("", "/**")
)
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


def validate_relative_prefix(value: str) -> str:
    """Return a slash-separated directory suffix or raise ValueError on unsafe syntax."""
    if not all(map(_is_folder_name, value.split("/"))):
        raise ValueError(f"Invalid prefix: {value!r}; use a relative directory.")
    return value


def validate_prefix(value: str) -> str:
    """Return a relative suffix or raise ValueError on unsafe or protected components."""
    if any(map(is_protected_name, validate_relative_prefix(value).split("/"))):
        raise ValueError(
            f"Invalid prefix: {value!r}; use an unprotected relative directory."
        )
    return value


def is_protected_name(name: str) -> bool:
    """Identify excluded .data-sync and *.lock names, including case aliases."""
    folded = name.casefold()
    return folded == STATE_DIR or folded.endswith(_LOCK_SUFFIX)


def physical_labdata(checkout: Path, root: Path) -> Path:
    """Return the physical path to an existing LabData directory.

    Raise if the path is unavailable or overlaps the checkout itself, its
    ancestors, its state, or its data locations (including their link targets).
    """
    return _validate_labdata(checkout, root, for_setup=True)


def _validate_labdata(checkout: Path, root: Path, *, for_setup: bool) -> Path:
    physical = _existing_directory(root)
    data_locations = [checkout / name for name in DATA_DIRS]
    state = checkout / STATE_DIR
    if (
        _within_tree(checkout, physical)
        or _within_tree(physical, state)
        or any(
            _within_tree(physical, location, follow_symlinks=for_setup)
            for location in data_locations
        )
        or (
            for_setup
            and any(
                root.absolute().is_relative_to(location)
                for location in (*data_locations, state)
            )
        )
    ):
        raise ValueError(
            f"LabData root overlaps checkout, its data or its state: {root}"
        )
    return physical


def _existing_directory(root: Path) -> Path:
    try:
        physical = root.resolve(strict=True)
        mode = physical.stat().st_mode
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise ValueError(f"LabData root must be an existing directory: {root}") from exc
    if not stat.S_ISDIR(mode):
        raise ValueError(f"LabData root must be an existing directory: {root}")
    return physical


def _within_tree(path: Path, tree: Path, *, follow_symlinks: bool = True) -> bool:
    # Compare filesystem identities, including alternate casing on macOS.
    try:
        identity = tree.stat(follow_symlinks=follow_symlinks)
    except FileNotFoundError:
        return False
    return any(
        os.path.samestat(identity, ancestor.stat())
        for ancestor in (path, *path.parents)
    )


def local_scope(checkout: Path, labdata: Path, prefix: str | None) -> Path:
    """Select the saved physical LabData root or a relative subdirectory.

    Check physical checkout data locations but not the targets of its data links.
    Raise for an unavailable or moved root, an unsafe prefix, or an existing
    prefix component known not to be a physical directory. Leave missing or
    inaccessible prefixes to the caller; rclone can create a missing destination.
    """
    root = _validate_labdata(checkout, labdata, for_setup=False)
    if root != labdata:
        raise ValueError(f"LabData root is no longer physical: {labdata}")
    if prefix is None:
        return root
    prefix = validate_prefix(prefix)
    component = root
    for part in prefix.split("/"):
        component /= part
        try:
            entry = component.lstat()
        except OSError:
            # Let rclone handle missing or uninspectable paths, not an empty tree.
            break
        validate_scope_component(component, entry)
    return root / prefix


def validate_scope_component(component: Path, entry: os.stat_result) -> None:
    """Require an existing LabData component to be a physical, unprotected directory.

    Pass its non-following stat result. Raise ValueError for a link, junction,
    non-directory or protected name, including aliases if the name resolves.
    The caller decides how to handle a component that could not be inspected.
    """
    if is_link_entry(entry):
        raise ValueError(f"LabData prefix contains a link: {component}")
    if not stat.S_ISDIR(entry.st_mode):
        raise ValueError(f"LabData prefix is not a directory: {component}")
    try:
        canonical = component.resolve(strict=True)
    except OSError:
        return  # The directory's canonical name is unavailable.
    if is_protected_name(canonical.name):
        raise ValueError(f"Invalid prefix: {component} names protected {canonical}")


def is_link_entry(entry: os.stat_result) -> bool:
    """Identify a symlink or Windows junction from its non-following stat."""
    return stat.S_ISLNK(entry.st_mode) or (
        sys.platform == "win32"
        and entry.st_reparse_tag == stat.IO_REPARSE_TAG_MOUNT_POINT
    )


def _is_folder_name(value: str) -> bool:
    return (
        bool(value)
        and value not in (".", "..")
        and not value.startswith("-")
        and not value.endswith((".", " "))
        and not any(char in value for char in '/\\:*?"<>|\r\n\x00')
    )


def load_default_prefix(settings_dir: Path) -> str | None:
    """Read the checkout's UTF-8 prefix; return None only if the file is absent.

    Raise ValueError for malformed content and propagate other read errors.
    """
    path = settings_dir / "prefix"
    try:
        return validate_prefix(path.read_text(encoding="utf-8").removesuffix("\n"))
    except FileNotFoundError:
        return None
    except ValueError as exc:
        raise ValueError(
            f"Invalid default transfer prefix in {path}; replace it with setup --prefix. {exc}"
        ) from exc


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
    _write_setting(
        settings_dir,
        "sync.json",
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
    )


def save_default_prefix(settings_dir: Path, prefix: str) -> None:
    """Atomically save a relative transfer prefix in the existing settings_dir.

    Raise ValueError if the prefix is unsafe, or OSError if it cannot be saved.
    """
    _write_setting(settings_dir, "prefix", validate_prefix(prefix) + "\n")


def _write_setting(settings_dir: Path, filename: str, text: str) -> None:
    with tempfile.TemporaryDirectory(dir=settings_dir) as staging:
        temporary = Path(staging) / filename
        temporary.write_text(text, encoding="utf-8")
        temporary.chmod(0o600)
        atomic_replace(temporary, settings_dir / filename)
