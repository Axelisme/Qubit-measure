"""Refresh the whole-root Drive index and project one bisync scope from it."""

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from time import time

from .drive import (
    CloudItem,
    CloudListing,
    DriveAccess,
    InvalidPageToken,
    SkippedCloudItem,
)
from .names import unique_cloud_folder
from .state import CloudIndex, StateStore

_FULL_LISTING_AGE_SECONDS = 24 * 60 * 60


@dataclass(frozen=True)
class CloudScope:
    """Current Drive metadata for the requested sync path."""

    folder_id: str | None  # ID of the scope folder, or None if it does not exist.
    listing: CloudListing  # Live descendants, not including the scope folder.
    ancestors: Mapping[str, str]  # Indexed folders along PATH, not including the root.


def read_cloud_scope(
    drive: DriveAccess,
    store: StateStore,
    root_id: str,
    prefix: str | None,
    *,
    dry_run: bool,
    case_sensitive: bool,
) -> CloudScope:
    """Refresh the index for root_id, then read the validated PATH (None for all).

    The index includes previous sync batches' writes because Drive may report
    them later. Apply the latest feed records by ID without waiting for missing
    changes. Rebuild if the index or cursor is missing, the cursor is rejected,
    or the last full listing is more than 24 hours old. Dry runs do not save
    the result. Resolve each PATH component using the local case sensitivity.
    Drive and state errors propagate; a missing PATH returns an empty listing
    with the known ancestors.
    """
    previous = store.read_cloud_index()
    index = _refresh(drive, root_id, previous)
    scope = _scope(
        root_id, prefix, _by_parent(index.items.values()), case_sensitive=case_sensitive
    )
    if not dry_run:
        store.write_cloud_index(index, previous)
    return scope


def _refresh(
    drive: DriveAccess, root_id: str, previous: CloudIndex | None
) -> CloudIndex:
    now = time()
    if previous is not None and now - previous.listed_at <= _FULL_LISTING_AGE_SECONDS:
        try:
            return _apply_changes(drive, root_id, previous)
        except InvalidPageToken:
            # Discard the rejected cursor and rebuild from a new checkpoint.
            pass
    # Capture the cursor before listing so changes during the scan replay.
    token = drive.start_page_token()
    listing = drive.list_items(root_id)
    return CloudIndex(_by_id(listing), token, now)


def _apply_changes(drive: DriveAccess, root_id: str, index: CloudIndex) -> CloudIndex:
    changes = drive.list_changes(index.page_token)
    if not changes.items:
        return replace(index, page_token=changes.next_token)
    items = dict(index.items)
    for item_id, item in changes.items.items():
        if item_id == root_id:
            continue
        if item is None:
            items.pop(item_id, None)
        else:
            items[item_id] = item
    children = _by_parent(items.values())
    entering = _entering_folders(root_id, children, index.items)
    if entering:
        _recover_subtrees(drive, items, children, entering)
        children = _by_parent(items.values())
    # Drive's feed is account-wide. Only descendants of the resolved root
    # belong to this index, regardless of their location in My Drive.
    rooted = _descendants(root_id, children)
    return CloudIndex(
        {item.id: item for item in rooted}, changes.next_token, index.listed_at
    )


def _entering_folders(
    root_id: str,
    children: Mapping[str, Iterable[CloudItem | SkippedCloudItem]],
    indexed: Mapping[str, CloudItem | SkippedCloudItem],
) -> list[str]:
    """Find the first uncached folder on each rooted branch of the new graph."""
    entering: list[str] = []
    pending = [root_id]
    while pending:
        for item in children.get(pending.pop(), ()):
            if isinstance(item, CloudItem) and item.is_dir:
                if item.id in indexed:
                    pending.append(item.id)
                else:
                    entering.append(item.id)
    return entering


def _recover_subtrees(
    drive: DriveAccess,
    items: dict[str, CloudItem | SkippedCloudItem],
    children: Mapping[str, Iterable[CloudItem | SkippedCloudItem]],
    entering: Iterable[str],
) -> None:
    # A move into the root or a restore may have no descendant change records.
    # Replace each entering subtree with one current listing. Drop the feed's
    # subtree rows first, so a listed descendant can supersede an older row.
    fresh: dict[str, CloudItem | SkippedCloudItem] = {}
    for folder_id in entering:
        for item in _descendants(folder_id, children):
            del items[item.id]
        fresh.update(_by_id(drive.list_items(folder_id)))
    items.update(fresh)


def _by_id(listing: CloudListing) -> dict[str, CloudItem | SkippedCloudItem]:
    return {item.id: item for item in (*listing.items, *listing.skipped)}


def _by_parent(
    items: Iterable[CloudItem | SkippedCloudItem],
) -> dict[str, list[CloudItem | SkippedCloudItem]]:
    children: dict[str, list[CloudItem | SkippedCloudItem]] = defaultdict(list)
    for item in items:
        children[item.parent_id].append(item)
    return children


def _descendants(
    folder_id: str, children: Mapping[str, Iterable[CloudItem | SkippedCloudItem]]
) -> Iterator[CloudItem | SkippedCloudItem]:
    pending = [folder_id]
    while pending:
        for item in children.get(pending.pop(), ()):
            yield item
            if isinstance(item, CloudItem) and item.is_dir:
                pending.append(item.id)


def _scope(
    root_id: str,
    prefix: str | None,
    children: Mapping[str, Iterable[CloudItem | SkippedCloudItem]],
    *,
    case_sensitive: bool,
) -> CloudScope:
    folder_id = root_id
    ancestors: dict[str, str] = {}
    path = ""
    for part in prefix.split("/") if prefix is not None else ():
        folder = unique_cloud_folder(
            children.get(folder_id, ()), part, case_sensitive=case_sensitive
        )
        if folder is None:
            return CloudScope(None, CloudListing((), ()), ancestors)
        folder_id = folder.id
        path = f"{path}/{part}" if path else part
        ancestors[path] = folder_id
    items: list[CloudItem] = []
    skipped: list[SkippedCloudItem] = []
    for item in _descendants(folder_id, children):
        if isinstance(item, CloudItem):
            items.append(item)
        else:
            skipped.append(item)
    return CloudScope(folder_id, CloudListing(tuple(items), tuple(skipped)), ancestors)
