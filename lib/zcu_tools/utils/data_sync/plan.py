"""Compute the effects needed to synchronize a selected pair of subtrees."""

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from functools import cache
from graphlib import CycleError, TopologicalSorter
from itertools import chain
from typing import Literal

from .drive import CloudItem, CloudListing
from .local import LocalItem, LocalScan, read_md5
from .names import Skipped, SyncNames, filter_names, is_under
from .settings import validate_prefix
from .state import StateChanges, StateEntry, synchronized_entry

type Side = Literal["local", "cloud"]


@dataclass(frozen=True)
class Action:
    """An unapplied change to the target tree."""

    kind: Literal["move", "copy", "mkdir", "delete", "mtime"]
    target: Side  # Side receiving the change; for copy the other side is the source.
    path: str  # Destination for move; final post-move path for all other actions.
    is_dir: bool  # True when the action concerns a directory.
    previous_path: str | None = None  # Current target path, only for move actions.
    cloud_item: CloudItem | None = None  # Existing Drive item for cloud move/delete.
    mtime_ms: int | None = (
        None  # Cloud timestamp (Unix milliseconds) for mtime actions.
    )
    copy_bytes: int | None = None  # Source bytes for a copy, if known.


@dataclass(frozen=True)
class Conflict:
    """An unresolved item or directory subtree that must not be changed."""

    path: str  # Former path, or shared path of a previously untracked item.
    local: str  # Human-readable reason describing the local outcome.
    cloud: str  # Human-readable reason describing the cloud outcome.


@dataclass(frozen=True)
class SyncPlan:
    """Proposed effects and immediately safe state-only updates for one scope."""

    actions: tuple[Action, ...]  # Effects; do not assume this tuple is apply order.
    state: StateChanges  # Only already-converged items and removals.
    conflicts: tuple[Conflict, ...]  # Preserve these and their baselines.
    skipped: tuple[Skipped, ...]  # Do not synchronize or record these items.
    move_batches: tuple[
        tuple[Action, ...], ...
    ]  # In apply order, with current sources.


def plan_sync(
    prefix: str | None,
    local: LocalScan,
    cloud_scope_id: str | None,
    cloud: CloudListing,
    baseline: Mapping[str, StateEntry],
    *,
    case_sensitive: bool,
) -> SyncPlan:
    """Plan one validated PATH against its local scan, Drive listing and state.

    None selects the full roots. Supply the ID of the folder at PATH (not
    necessarily the Drive root), or None with an empty listing if absent.
    Read the baseline for this same scope. Tell the planner whether the local
    filesystem at PATH is case-sensitive. Both rclone backends must use their
    v1.75.2 default encodings. No tree or cache writes are made. Invalid scope
    or disconnected Drive entries raise ValueError; local read errors propagate.
    """
    if prefix is not None:
        validate_prefix(prefix)
        for path in chain(local.items, local.ignored, local.protected, baseline):
            if not path.startswith(prefix + "/"):
                raise ValueError(f"Item is outside the selected scope: {path!r}")
    names = filter_names(
        prefix or "", local, cloud_scope_id, cloud, case_sensitive=case_sensitive
    )

    @cache
    def md5(item: LocalItem) -> str:
        return read_md5(local.root, item)

    tracked = _classify(names.local, names.cloud, baseline, md5)
    return _merge(names, tracked, md5)


def _match_content(
    local: LocalItem,
    cloud: CloudItem,
    md5: Callable[[LocalItem], str],
    *,
    trust_mtime: bool,
) -> bool:
    if local.is_dir or cloud.is_dir:
        return local.is_dir == cloud.is_dir
    return local.size == cloud.size and (
        (trust_mtime and local.mtime_ms == cloud.mtime_ms)
        or (cloud.md5 is not None and md5(local) == cloud.md5)
    )


def _mtime_action(local: LocalItem, cloud: CloudItem) -> Action | None:
    if (
        not local.is_dir
        and cloud.mtime_ms is not None
        and (local.mtime_ms != cloud.mtime_ms)
    ):
        return Action("mtime", "local", local.path, False, mtime_ms=cloud.mtime_ms)
    return None


@dataclass(frozen=True)
class _Tracked:
    """One former item, resolved to its current paths and independent changes."""

    old: StateEntry
    local: LocalItem | None
    cloud: CloudItem | None
    cloud_path: str | None
    local_move: bool
    cloud_move: bool
    local_edit: bool
    cloud_edit: bool


def _expected(path: str, directories: Mapping[str, str]) -> str:
    """Project a path through its nearest already-resolved directory."""
    parent = path.rpartition("/")[0]
    while parent:
        if parent in directories:
            return directories[parent] + path[len(parent) :]
        parent = parent.rpartition("/")[0]
    return path


def _local_edit(
    item: LocalItem,
    old: StateEntry,
    md5: Callable[[LocalItem], str],
) -> bool:
    if item.is_dir != old.is_dir:
        return True
    if item.is_dir:
        return False
    if item.size != old.size:
        return True
    return item.mtime_ms != old.mtime_ms and (old.md5 is None or md5(item) != old.md5)


def _cloud_edit(item: CloudItem, old: StateEntry) -> bool:
    if item.id != old.cloud_id or item.is_dir != old.is_dir:
        return True
    if item.is_dir:
        return False
    if item.size is not None and item.size != old.size:
        return True
    if item.md5 is not None and old.md5 is not None:
        return item.md5 != old.md5
    return item.mtime_ms is not None and item.mtime_ms != old.mtime_ms


def _classify(
    local: Mapping[str, LocalItem],
    cloud: Mapping[str, CloudItem],
    baseline: Mapping[str, StateEntry],
    md5: Callable[[LocalItem], str],
) -> list[_Tracked]:
    """Resolve both identities, suppressing moves inherited from directories."""
    local_inodes: dict[tuple[int, int], list[LocalItem]] = defaultdict(list)
    for item in local.values():
        local_inodes[item.inode].append(item)
    cloud_ids = {item.id: (path, item) for path, item in cloud.items()}
    used_cloud = {old.cloud_id for old in baseline.values()}
    local_dirs: dict[str, str] = {}
    cloud_dirs: dict[str, str] = {}
    used_local = set(baseline)
    tracked: list[_Tracked] = []
    for path, old in sorted(baseline.items()):
        left_expected = _expected(path, local_dirs)
        right_expected = _expected(path, cloud_dirs)
        right_path, right = cloud_ids.get(old.cloud_id, (None, None))
        left = local.get(path)
        if left is None:
            left = _find_local_relocation(
                local,
                local_inodes.get(old.inode, ()),
                used_local,
                left_expected,
                old,
                md5,
            )
        if left is None:
            left = _find_local_replacement(local, used_local, right_path, right, md5)
        if right is None:
            right_path, right = _find_cloud_replacement(
                cloud,
                used_cloud,
                right_expected,
                left,
                md5,
            )
        if left is not None:
            used_local.add(left.path)
            if old.is_dir and left.is_dir:
                local_dirs[path] = left.path
        if right is not None and right_path is not None:
            used_cloud.add(right.id)
            if old.is_dir and right.is_dir:
                cloud_dirs[path] = right_path
        tracked.append(
            _Tracked(
                old,
                left,
                right,
                right_path,
                left is not None and left.path != left_expected,
                right_path is not None and right_path != right_expected,
                left is not None and _local_edit(left, old, md5),
                right is not None and _cloud_edit(right, old),
            )
        )
    return tracked


def _find_local_relocation(
    local: Mapping[str, LocalItem],
    identity: Sequence[LocalItem],
    used: set[str],
    expected: str,
    old: StateEntry,
    md5: Callable[[LocalItem], str],
) -> LocalItem | None:
    if len(identity) == 1:
        candidate = identity[0]
        # At a new path, a recycled inode alone does not prove a move.
        if candidate.path not in used and (
            candidate.path == expected or not _local_edit(candidate, old, md5)
        ):
            return candidate
    # An edit (e.g. atomic save) can change inode at an inherited path.
    return None if expected in used else local.get(expected)


def _find_local_replacement(
    local: Mapping[str, LocalItem],
    used: set[str],
    path: str | None,
    right: CloudItem | None,
    md5: Callable[[LocalItem], str],
) -> LocalItem | None:
    """Recover a download that replaced the inode at the moved cloud path."""
    if path is None or right is None or path in used:
        return None
    left = local.get(path)
    return (
        left
        if left is not None
        and _match_content(
            left,
            right,
            md5,
            trust_mtime=False,
        )
        else None
    )


def _find_cloud_replacement(
    cloud: Mapping[str, CloudItem],
    used_ids: set[str],
    expected: str,
    left: LocalItem | None,
    md5: Callable[[LocalItem], str],
) -> tuple[str | None, CloudItem | None]:
    """Recover a copy that introduced a new ID before state was saved."""
    at_expected = cloud.get(expected)
    if at_expected is not None and at_expected.id not in used_ids:
        return expected, at_expected
    if left is not None and not left.is_dir:
        at_left = cloud.get(left.path)
        if (
            at_left is not None
            and at_left.id not in used_ids
            and _match_content(
                left,
                at_left,
                md5,
                trust_mtime=False,
            )
        ):
            return left.path, at_left
    return None, None


def _merge(
    names: SyncNames,
    tracked: list[_Tracked],
    md5: Callable[[LocalItem], str],
) -> SyncPlan:
    reserved, skipped, excluded_ancestors = _reserve_skips(names, tracked)
    used_local = {entry.local.path for entry in tracked if entry.local is not None}
    used_cloud = {entry.cloud_path for entry in tracked}
    new_local = {
        path: item
        for path, item in names.local.items()
        if path not in used_local and not is_under(reserved, path)
    }
    new_cloud = {
        path: item
        for path, item in names.cloud.items()
        if path not in used_cloud and not is_under(reserved, path)
    }
    adopted, rows, adoption_conflicts = _adopt(new_local, new_cloud, md5)
    eligible = [
        entry
        for entry in tracked
        if not any(is_under(reserved, path) for path in _paths(entry))
    ]
    moves = _decide_moves(eligible)
    tracked_conflicts = _tracked_conflicts(
        eligible,
        new_local,
        new_cloud,
        _move_collisions(eligible, moves, names.local, names.cloud),
        md5,
        excluded_ancestors=excluded_ancestors,
    )
    adopted_conflicts = [
        ((conflict.path,), conflict) for conflict in adoption_conflicts
    ]
    conflicts, blocked = _block_conflicts([*adopted_conflicts, *tracked_conflicts])
    blocked.update(reserved)
    move_batches = _order_moves(eligible, moves, blocked, conflicts)
    actions, state = _merge_tracked(eligible, moves, blocked, md5)
    actions.extend(action for action in adopted if not is_under(blocked, action.path))
    upsert = (*state.upsert, *(row for row in rows if not is_under(blocked, row.path)))
    return SyncPlan(
        tuple(actions),
        StateChanges(upsert, state.remove),
        tuple(conflicts),
        tuple(skipped),
        move_batches,
    )


def _merge_tracked(
    entries: list[_Tracked],
    moves: Mapping[str, Action],
    blocked: set[str],
    md5: Callable[[LocalItem], str],
) -> tuple[list[Action], StateChanges]:
    """Reconcile tracked items in ancestor order, preserving blocked records."""
    actions: list[Action] = []
    rows: list[StateEntry] = []
    removed: list[str] = []
    destinations: dict[str, str] = {}
    for entry in entries:
        old, left, right = entry.old, entry.local, entry.cloud
        path = _destination(entry, destinations)
        if any(is_under(blocked, name) for name in (*_paths(entry), path)):
            continue
        if old.is_dir:
            destinations[old.path] = path
        changes = _effects(entry, path, moves.get(old.path), md5)
        actions.extend(changes)
        if left is None and right is None:
            removed.append(old.path)
        elif (
            not changes
            and left is not None
            and right is not None
            and (left.path == entry.cloud_path)
        ):
            row = synchronized_entry(left, right)
            if row != old:
                rows.append(row)
                if row.path != old.path:
                    removed.append(old.path)
    return actions, StateChanges(tuple(rows), tuple(removed))


def _paths(entry: _Tracked) -> tuple[str, ...]:
    return tuple(
        path
        for path in (
            entry.old.path,
            entry.local.path if entry.local else None,
            entry.cloud_path,
        )
        if path is not None
    )


def _reserve_skips(
    names: SyncNames,
    tracked: list[_Tracked],
) -> tuple[set[str], list[Skipped], set[str]]:
    """Reserve skipped items and identify directories that cannot move or be deleted."""
    blocked = names.blocked.copy()
    reports = list(names.skipped)
    for entry in tracked:
        paths = _paths(entry)
        if (
            entry.old.cloud_id in names.cloud_ids
            or (entry.local is None and entry.old.inode in names.local_inodes)
            or any(is_under(blocked, path) for path in paths)
        ):
            blocked.update(paths)
    ancestors = names.excluded_parents.copy()
    for path in chain(blocked, names.excluded_parents):
        while parent := path.rpartition("/")[0]:
            ancestors.add(parent)
            path = parent
    for entry in tracked:
        if not entry.old.is_dir:
            continue
        paths = _paths(entry)
        if (entry.local_move or entry.cloud_move) and any(
            path in ancestors for path in paths
        ):
            blocked.update(paths)
            reports.append(Skipped(entry.old.path, "contains excluded descendants"))
    return blocked, reports, ancestors


def _excluded_deletion(entry: _Tracked, ancestors: set[str]) -> tuple[str, str] | None:
    """Block a folder deletion before any descendant actions or state changes."""
    left, right = entry.local, entry.cloud
    if (
        left is None
        and right is not None
        and right.is_dir
        and entry.cloud_path in ancestors
    ):
        return "deleted", "contains excluded items"
    if right is None and left is not None and left.is_dir and left.path in ancestors:
        return "contains excluded items", "deleted"
    return None


def _destination(entry: _Tracked, directories: Mapping[str, str]) -> str:
    if entry.local_move and entry.local is not None:
        return entry.local.path
    if entry.cloud_move and entry.cloud_path is not None:
        return entry.cloud_path
    return _expected(entry.old.path, directories)


def _describe(path: str | None, *, move: bool, edit: bool) -> str:
    if path is None:
        return "deleted"
    if move:
        return f"moved to {path!r}" + (" and modified" if edit else "")
    return "modified" if edit else "unchanged"


def _descendant_changes(
    tracked: list[_Tracked],
    new_items: Mapping[str, LocalItem | CloudItem],
    side: Side,
) -> dict[str, set[str]]:
    """Report descendant effects by ancestor, in baseline coordinates."""
    changes: dict[str, set[str]] = defaultdict(set)

    def record(path: str, change: str) -> None:
        while parent := path.rpartition("/")[0]:
            changes[parent].add(change)
            path = parent

    for path in new_items:
        record(path, "added")
    for entry in tracked:
        if entry.local is None and entry.cloud is None:
            continue  # Both sides deleted this child, including after interruption.
        if side == "local":
            path = entry.local.path if entry.local is not None else None
            move, edit = entry.local_move, entry.local_edit
        else:
            path = entry.cloud_path
            move, edit = entry.cloud_move, entry.cloud_edit
        if path is None:
            record(entry.old.path, "deleted")
        if move:
            record(entry.old.path, "moved")
            if path is not None:
                record(path, "moved")
        if edit:
            record(entry.old.path, "modified")
    return changes


def _decide_moves(tracked: list[_Tracked]) -> dict[str, Action]:
    """Choose the moving side once, for both collision checks and effects."""
    destinations: dict[str, str] = {}
    moves: dict[str, Action] = {}
    for entry in tracked:
        path = _destination(entry, destinations)
        if entry.old.is_dir:
            destinations[entry.old.path] = path
        left, right = entry.local, entry.cloud
        if left is None or right is None:
            continue
        if entry.local_move and path != entry.cloud_path:
            moves[entry.old.path] = Action(
                "move", "cloud", path, left.is_dir, entry.cloud_path, right
            )
        elif entry.cloud_move and path != left.path:
            moves[entry.old.path] = Action(
                "move", "local", path, right.is_dir, left.path
            )
    return moves


def _order_moves(
    entries: list[_Tracked],
    moves: Mapping[str, Action],
    blocked: set[str],
    conflicts: list[Conflict],
) -> tuple[tuple[Action, ...], ...]:
    """Reserve unorderable subtrees in the plan, then schedule the remaining moves."""
    by_move = {
        moves[entry.old.path]: entry for entry in entries if entry.old.path in moves
    }
    while True:
        eligible = [
            move
            for move, entry in by_move.items()
            if not any(is_under(blocked, path) for path in _paths(entry))
        ]
        batches, remaining = _schedule_moves(eligible)
        if not remaining:
            return batches
        for move in eligible:
            if move not in remaining:
                continue
            entry = by_move[move]
            blocked.update(_paths(entry))
            reason, moved = "no valid move order", f"moved to {move.path!r}"
            pair = (reason, moved) if move.target == "local" else (moved, reason)
            conflicts.append(Conflict(entry.old.path, *pair))


def _move_origin(move: Action) -> str:
    if move.previous_path is None:
        raise ValueError(f"Move has no source: {move.path!r}")
    return move.previous_path


def _destination_dependencies(actions: list[Action]) -> TopologicalSorter[Action]:
    """Wait for destination ancestors to be moved into place or vacated."""
    by_new = {(move.target, move.path): move for move in actions if move.is_dir}
    by_old = {
        (move.target, _move_origin(move)): move for move in actions if move.is_dir
    }
    graph = TopologicalSorter[Action]()
    for move in actions:
        graph.add(move)
        parent = move.path
        while parent := parent.rpartition("/")[0]:
            for index in (by_new, by_old):
                dependency = index.get((move.target, parent))
                if dependency is not None and dependency != move:
                    graph.add(move, dependency)
    return graph


def _schedule_moves(
    actions: list[Action],
) -> tuple[tuple[tuple[Action, ...], ...], set[Action]]:
    graph = _destination_dependencies(actions)
    # After a cycle, the independent nodes are still available through get_ready().
    with suppress(CycleError):
        graph.prepare()
    remaining = set(actions)
    ready: list[Action] = []
    batches: list[tuple[Action, ...]] = []
    moved: dict[Side, dict[str, str]] = {"local": {}, "cloud": {}}
    while graph.is_active():
        ready.extend(graph.get_ready())
        batch = _ready_moves(ready, moved)
        if not batch:
            break
        graph.done(*batch)
        remaining.difference_update(batch)
        ready = [move for move in ready if move not in batch]
        batches.append(
            tuple(
                replace(move, previous_path=source)
                for move, source in batch.items()
                if source != move.path
            )
        )
        for move in batch:
            if move.is_dir:
                moved[move.target][_move_origin(move)] = move.path
    return tuple(batches), remaining


def _ready_moves(
    ready: list[Action], moved: Mapping[Side, Mapping[str, str]]
) -> dict[Action, str]:
    sources = {
        move: _expected(_move_origin(move), moved[move.target]) for move in ready
    }
    batch: dict[Action, str] = {}
    directories: dict[Side, set[str]] = {"local": set(), "cloud": set()}
    for move, source in sorted(sources.items(), key=lambda pair: pair[1].count("/")):
        # Prefer outer source folders only when destination prerequisites allow it.
        if is_under(directories[move.target], source):
            continue
        if move.is_dir and move.path.startswith(source + "/"):
            continue  # A rename cannot put a folder inside its own current subtree.
        batch[move] = source
        if move.is_dir:
            directories[move.target].add(source)
    return batch


def _move_collisions(
    tracked: list[_Tracked],
    moves: Mapping[str, Action],
    local: Mapping[str, LocalItem],
    cloud: Mapping[str, CloudItem],
) -> dict[str, tuple[str, str]]:
    """Check occupied targets both before and after inherited folder moves."""
    directory_moves: dict[Side, dict[str, str]] = {"local": {}, "cloud": {}}
    for entry in tracked:
        if (
            entry.old.is_dir
            and (move := moves.get(entry.old.path)) is not None
            and move.previous_path is not None
        ):
            directory_moves[move.target][move.previous_path] = move.path
    projections = {
        "local": _inherit_occupancy(local, directory_moves["local"]),
        "cloud": _inherit_occupancy(cloud, directory_moves["cloud"]),
    }

    conflicts: dict[str, tuple[str, str]] = {}
    for old_path, move in moves.items():
        side, origin, target = move.target, move.previous_path, move.path
        items = local if side == "local" else cloud
        projected = projections[side].get(target, set())
        if (target != origin and target in items) or projected - {origin}:
            occupied = f"{target!r} is occupied by a different item"
            moved = f"moved to {target!r}"
            conflicts[old_path] = (
                (occupied, moved) if side == "local" else (moved, occupied)
            )
    return conflicts


def _inherit_occupancy(
    items: Mapping[str, LocalItem | CloudItem],
    directories: Mapping[str, str],
) -> dict[str, set[str]]:
    """Map targets implicitly occupied by existing descendants after folder moves."""
    projected: dict[str, set[str]] = defaultdict(set)
    if directories:
        for original in items:
            path = _expected(original, directories)
            if path != original:
                projected[path].add(original)
    return projected


def _tracked_conflicts(
    tracked: list[_Tracked],
    new_local: Mapping[str, LocalItem],
    new_cloud: Mapping[str, CloudItem],
    collisions: Mapping[str, tuple[str, str]],
    md5: Callable[[LocalItem], str],
    *,
    excluded_ancestors: set[str],
) -> list[tuple[tuple[str, ...], Conflict]]:
    local_subtree = _descendant_changes(tracked, new_local, "local")
    cloud_subtree = _descendant_changes(tracked, new_cloud, "cloud")
    candidates: list[tuple[tuple[str, ...], Conflict]] = []
    for entry in tracked:
        pair = (
            _excluded_deletion(entry, excluded_ancestors)
            or _item_conflict(entry, md5)
            or collisions.get(entry.old.path)
        )
        if pair is None and entry.old.is_dir:
            pair = _folder_conflict(entry, local_subtree, cloud_subtree)
        if pair is not None:
            candidates.append((_paths(entry), Conflict(entry.old.path, *pair)))
    return candidates


def _block_conflicts(
    candidates: list[tuple[tuple[str, ...], Conflict]],
) -> tuple[list[Conflict], set[str]]:
    """Reserve conflicting paths, including both versions of moved subtrees."""
    conflicts: list[Conflict] = []
    blocked: set[str] = set()
    for paths, conflict in sorted(
        candidates,
        key=lambda item: (
            min(path.count("/") for path in item[0]),
            item[1].path,
        ),
    ):
        if not any(is_under(blocked, path) for path in paths):
            conflicts.append(conflict)
        blocked.update(paths)
    return conflicts, blocked


def _item_conflict(
    entry: _Tracked,
    md5: Callable[[LocalItem], str],
) -> tuple[str, str] | None:
    left, right = entry.local, entry.cloud
    left_result = _describe(
        left.path if left else None, move=entry.local_move, edit=entry.local_edit
    )
    right_result = _describe(
        entry.cloud_path, move=entry.cloud_move, edit=entry.cloud_edit
    )
    if left is None or right is None:
        if entry.local_move or entry.local_edit or entry.cloud_move or entry.cloud_edit:
            return left_result, right_result
        return None
    if left.is_dir != right.is_dir:
        return left_result, right_result
    if left.path != entry.cloud_path and (
        (entry.local_move and (entry.cloud_move or entry.cloud_edit))
        or (entry.cloud_move and (entry.local_move or entry.local_edit))
    ):
        return left_result, right_result
    if (
        entry.local_edit
        and entry.cloud_edit
        and not _match_content(
            left,
            right,
            md5,
            trust_mtime=False,
        )
    ):
        return left_result, right_result
    return None


def _folder_conflict(
    entry: _Tracked,
    local: Mapping[str, set[str]],
    cloud: Mapping[str, set[str]],
) -> tuple[str, str] | None:
    left, right = entry.local, entry.cloud
    if left is None and right is None:
        return None
    if left is not None and left.path == entry.cloud_path:
        return None
    path = entry.old.path
    if (left is None or entry.local_move) and (opposite := cloud.get(path)):
        return (
            _describe(
                left.path if left else None,
                move=entry.local_move,
                edit=entry.local_edit,
            ),
            ", ".join(sorted(opposite)) + " descendants",
        )
    if (right is None or entry.cloud_move) and (opposite := local.get(path)):
        return (
            ", ".join(sorted(opposite)) + " descendants",
            _describe(entry.cloud_path, move=entry.cloud_move, edit=entry.cloud_edit),
        )
    return None


def _effects(
    entry: _Tracked,
    path: str,
    move: Action | None,
    md5: Callable[[LocalItem], str],
) -> list[Action]:
    """Emit effects only after conflicts for this item and its ancestors are excluded."""
    left, right = entry.local, entry.cloud
    if left is None and right is not None:
        return [Action("delete", "cloud", path, right.is_dir, cloud_item=right)]
    if right is None and left is not None:
        return [Action("delete", "local", path, left.is_dir)]
    if left is None or right is None:
        return []
    actions = [move] if move is not None else []
    if entry.local_edit != entry.cloud_edit:
        if not _match_content(left, right, md5, trust_mtime=False):
            target = "cloud" if entry.local_edit else "local"
            size = left.size if entry.local_edit else right.size
            return [*actions, Action("copy", target, path, False, copy_bytes=size)]
        if (
            right.id != entry.old.cloud_id
            and not entry.local_move
            and not entry.cloud_move
        ):
            return actions  # Identical replacement at the same path: adopt its ID only.
    if (align := _mtime_action(left, right)) is not None:
        actions.append(replace(align, path=path))
    return actions


def _adopt(
    local: Mapping[str, LocalItem],
    cloud: Mapping[str, CloudItem],
    md5: Callable[[LocalItem], str],
) -> tuple[list[Action], list[StateEntry], list[Conflict]]:
    """Reconcile new paths without inferring any deletion."""
    actions: list[Action] = []
    rows: list[StateEntry] = []
    conflicts: list[Conflict] = []
    for path in sorted(local.keys() | cloud.keys()):
        left, right = local.get(path), cloud.get(path)
        if left is None and right is not None:
            actions.append(
                Action(
                    "mkdir" if right.is_dir else "copy",
                    "local",
                    path,
                    right.is_dir,
                    copy_bytes=None if right.is_dir else right.size,
                )
            )
        elif right is None and left is not None:
            actions.append(
                Action(
                    "mkdir" if left.is_dir else "copy",
                    "cloud",
                    path,
                    left.is_dir,
                    copy_bytes=None if left.is_dir else left.size,
                )
            )
        elif left is not None and right is not None:
            if not _match_content(left, right, md5, trust_mtime=True):
                conflicts.append(
                    Conflict(path, "added different content", "added different content")
                )
            elif (align := _mtime_action(left, right)) is not None:
                actions.append(align)
            else:
                rows.append(synchronized_entry(left, right))
    return actions, rows, conflicts
