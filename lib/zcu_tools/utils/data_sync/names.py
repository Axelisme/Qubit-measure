"""Resolve Drive paths and exclude names that cannot round-trip to LabData."""

import os
from collections import defaultdict
from collections.abc import Iterable, Set
from dataclasses import dataclass, field

from .drive import CloudItem, CloudListing, DriveError, SkippedCloudItem
from .local import LocalItem, LocalScan
from .settings import is_protected_name

_WINDOWS_DEVICES = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"} | {
    prefix + digit for prefix in ("COM", "LPT") for digit in "123456789¹²³"
}


@dataclass(frozen=True)
class Skipped:
    """An entry whose name or kind cannot be synchronized."""

    path: str  # Root-relative display path; not necessarily a valid pathname.
    reason: str  # Human-readable reason why it and any descendants were skipped.


@dataclass(frozen=True)
class SyncNames:
    """Usable items and the occupied paths/identities excluded from synchronization."""

    local: dict[str, LocalItem]  # Usable local descendants by root-relative path.
    cloud: dict[str, CloudItem]  # Usable Drive descendants by root-relative path.
    blocked: set[str]  # Roots not to touch, even on the opposite side.
    excluded_parents: set[str]  # Parents of exclusions without a usable local path.
    local_inodes: set[tuple[int, int]]  # Excluded local (st_dev, st_ino) identities.
    cloud_ids: set[str]  # Excluded Drive identities.
    skipped: tuple[Skipped, ...]  # Exclusions to report; protected names are silent.


def is_under(roots: Set[str], path: str) -> bool:
    """Return whether a slash-separated path equals or descends from any root."""
    while path:
        if path in roots:
            return True
        path = path.rpartition("/")[0]
    return False


def _invalid_name(name: str) -> str | None:
    if name in ("", ".", "..") or "/" in name or "\x00" in name:
        return "invalid path component"
    # The default local encoder interprets these as a slash or a dot segment.
    # The default Drive encoder (InvalidUtf8) does not. CR/LF cannot be sent
    # literally as entries in a line-oriented transfer list.
    if (
        "／" in name
        or name in ("．", "．．")
        or "\r" in name
        or "\n" in name
        or any(0xD800 <= ord(char) <= 0xDFFF for char in name)
    ):
        return "name does not round-trip through rclone"
    return _windows_reason(name) if os.name == "nt" else None


def _windows_reason(name: str) -> str | None:
    if (
        any(char in '\\:*?"<>|' or ord(char) < 32 for char in name)
        or name.endswith((".", " "))
        or name.partition(".")[0].rstrip(" ").upper() in _WINDOWS_DEVICES
    ):
        return "invalid Windows name"
    if name.endswith(("␠", "．")) or any(
        char in "＼：＊？＂＜＞｜␡" or 0x2400 <= ord(char) <= 0x241F for char in name
    ):
        return "name does not round-trip through rclone"
    return None


@dataclass
class _Exclusions:
    """Accumulate the report and reservations during the two name scans."""

    reports: dict[str, str]
    blocked: set[str]
    cloud_ids: set[str] = field(default_factory=set)
    excluded_parents: set[str] = field(default_factory=set)

    def record_cloud(
        self,
        parent: str,
        name: str,
        path: str,
        reason: str | None,
    ) -> None:
        # A literal slash in a Drive name is not a local separator.
        if "/" not in name and name not in ("", ".", ".."):
            self.blocked.add(path)
        else:
            self.excluded_parents.add(parent)
        if reason is not None:
            self.reports[path] = reason


def _by_parent(
    listing: CloudListing,
    scope_id: str | None,
) -> dict[str, dict[str, list[CloudItem | SkippedCloudItem]]]:
    children: dict[str, dict[str, list[CloudItem | SkippedCloudItem]]] = defaultdict(
        dict
    )
    ids = {scope_id}
    for item in (*listing.items, *listing.skipped):
        if item.id in ids:
            raise ValueError(
                f"Drive item listed twice or matches the scope: {item.id!r}"
            )
        ids.add(item.id)
        children[item.parent_id].setdefault(item.name, []).append(item)
    return children


def _cloud_reason(name: str, items: list[CloudItem | SkippedCloudItem]) -> str | None:
    if len(items) > 1:
        return "duplicate Drive name"
    if isinstance(item := items[0], SkippedCloudItem):
        return f"unsupported Drive item ({item.mime_type})"
    return _invalid_name(name)


def unique_cloud_folder(
    siblings: Iterable[CloudItem | SkippedCloudItem],
    name: str,
    *,
    case_sensitive: bool,
) -> CloudItem | None:
    """Find a usable folder by exact component name, or return None if absent.

    Supply all live or indexed items in the parent, including skipped items.
    Raise DriveError if the name cannot be synced, is ambiguous, or is occupied
    by something other than a folder. Apply case folding on insensitive volumes.
    """
    if reason := _invalid_name(name):
        raise DriveError(f"Invalid Drive folder component {name!r}: {reason}.")
    folded = name.casefold()
    exact = []
    for item in siblings:
        if item.name == name:
            exact.append(item)
        elif not case_sensitive and item.name.casefold() == folded:
            raise DriveError(
                f"Drive folder component {name!r} has a case-insensitive name collision."
            )
    if not exact:
        return None
    if reason := _cloud_reason(name, exact):
        raise DriveError(f"Invalid Drive folder component {name!r}: {reason}.")
    first = exact[0]
    if not isinstance(first, CloudItem) or not first.is_dir:
        raise DriveError(f"Drive folder component {name!r} is not a folder.")
    return first


def _cloud_tree(
    prefix: str,
    scope_id: str | None,
    listing: CloudListing,
    excluded: _Exclusions,
) -> dict[str, CloudItem]:
    """Walk the listing once, retaining the IDs even under excluded branches."""
    children = _by_parent(listing, scope_id)
    cloud: dict[str, CloudItem] = {}
    pending = [(scope_id, prefix, True)] if scope_id is not None else []
    while pending:
        parent_id, parent, visible = pending.pop()
        for name, items in children.pop(parent_id, {}).items():
            path = f"{parent}/{name}" if parent else name
            protected = is_protected_name(name)
            reason = _cloud_reason(name, items)
            keep = visible and not (protected or reason)
            if visible and not keep:
                excluded.record_cloud(parent, name, path, None if protected else reason)
            for item in items:
                if not keep:
                    excluded.cloud_ids.add(item.id)
                if isinstance(item, CloudItem):
                    if keep:
                        cloud[path] = item
                    if item.is_dir:
                        pending.append((item.id, path, keep))
    if children:
        raise ValueError("Drive listing contains entries outside the scoped tree")
    return cloud


def _case_aliases(paths: Set[str]) -> set[str]:
    names: dict[str, set[str]] = defaultdict(set)
    for path in paths:
        names[path.casefold()].add(path)
    return {
        path for variants in names.values() if len(variants) > 1 for path in variants
    }


def filter_names(
    prefix: str,
    local: LocalScan,
    scope_id: str | None,
    listing: CloudListing,
    *,
    case_sensitive: bool,
) -> SyncNames:
    """Index named items below the PATH; use an empty prefix for the full root.

    The scope ID is the Drive folder containing the listing, or None for an
    absent scope. Entries not reachable from that folder raise ValueError.
    The caller supplies PATH's filesystem case sensitivity and ensures both
    rclone backends use their v1.75.2 default encodings.
    """
    reports = {path: "local link or special entry" for path in local.ignored}
    blocked = set(reports) | local.protected
    excluded = _Exclusions(reports, blocked)
    cloud = _cloud_tree(prefix, scope_id, listing, excluded)
    for path in sorted(local.items):
        if not is_under(blocked, path) and (
            reason := _invalid_name(path.rpartition("/")[2])
        ):
            blocked.add(path)
            reports[path] = reason
    if not case_sensitive:
        for path in _case_aliases(local.items.keys() | cloud.keys() | blocked):
            blocked.add(path)
            reports.setdefault(path, "case-insensitive name collision")
    usable_local = {}
    local_inodes = set()
    for path, item in local.items.items():
        if is_under(blocked, path):
            local_inodes.add(item.inode)
        else:
            usable_local[path] = item
    usable_cloud = {}
    for path, item in cloud.items():
        if is_under(blocked, path):
            excluded.cloud_ids.add(item.id)
        else:
            usable_cloud[path] = item
    return SyncNames(
        usable_local,
        usable_cloud,
        blocked,
        excluded.excluded_parents,
        local_inodes,
        excluded.cloud_ids,
        tuple(Skipped(path, reason) for path, reason in sorted(reports.items())),
    )
