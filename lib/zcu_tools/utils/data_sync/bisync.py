"""Apply a PATH-scoped synchronization plan and checkpoint completed work."""

import os
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from graphlib import TopologicalSorter
from pathlib import Path
from tempfile import TemporaryDirectory

from . import rclone
from .cloud_index import CloudScope, read_cloud_scope
from .drive import (
    CloudItem,
    CloudListing,
    DriveAccess,
    DriveError,
    DriveRelocation,
    SkippedCloudItem,
)
from .local import LocalScan, is_case_sensitive, scan_local
from .names import filter_names
from .plan import Action, SyncPlan, plan_sync
from .settings import STATE_DIR, SyncSettings
from .state import StateChanges, StateEntry, StateStore


@dataclass(frozen=True)
class BisyncOptions:
    """Validated local scope and runtime options for one bisync invocation."""

    prefix: str | None  # Validated PATH relative to the roots; None selects both roots.
    scope: Path  # Absolute, possibly absent local PATH under the physical LabData root.
    config_dir: Path  # Directory holding the rclone account file.
    cache_dir: (
        Path  # Tool cache for the baseline, verified rclone, and transfer scratch.
    )
    dry_run: bool  # Plan only, with no writes or prompts.
    force: bool  # Apply planned deletions without confirmation.


@dataclass
class _Run:
    selection: SyncSettings
    options: BisyncOptions
    drive: DriveAccess
    store: StateStore
    scope_id: str | None
    listing: CloudListing
    local: LocalScan
    case_sensitive: bool
    scope_ancestors: Mapping[str, str]
    pending_cloud: dict[str, CloudItem | SkippedCloudItem | None] = field(
        default_factory=dict, init=False
    )

    def plan(self, baseline: Mapping[str, StateEntry]) -> SyncPlan:
        return plan_sync(
            self.options.prefix,
            self.local,
            self.scope_id,
            self.listing,
            baseline,
            case_sensitive=self.case_sensitive,
        )

    def checkpoint(self) -> None:
        baseline = self.store.read(self.options.prefix)
        self.save_state(self.plan(baseline).state, baseline)

    def save_state(
        self, changes: StateChanges, baseline: Mapping[str, StateEntry]
    ) -> None:
        self.store.update(
            self.options.prefix,
            _keep_pending_ancestors(changes, baseline),
            cloud_changes=self.pending_cloud,
        )
        self.pending_cloud.clear()

    def cloud_paths(self) -> dict[str, CloudItem]:
        return filter_names(
            self.options.prefix or "",
            self.local,
            self.scope_id,
            self.listing,
            case_sensitive=self.case_sensitive,
        ).cloud

    def ensure_cloud_folder(self, path: str, folders: dict[str, str]) -> str:
        if path in folders:
            return folders[path]
        parent, _, name = path.rpartition("/")
        prefix = self.options.prefix or ""
        parent_id = self.ensure_cloud_folder(parent, folders)
        if path == prefix or prefix.startswith(path + "/"):
            siblings = self.drive.list_children({parent_id})
            existing = [
                item for item in siblings.items if item.name == name and item.is_dir
            ]
            indexed = self.scope_ancestors.get(path)
            if indexed is not None and (
                len(existing) != 1 or existing[0].id != indexed
            ):
                raise DriveError(
                    f"Drive folder {path!r} changed since the index refresh."
                )
            if len(existing) == 1 and path != prefix:
                folder = existing[0]
                if indexed is None:
                    self.recover_cloud_ancestor(folder)
                folders[path] = folder.id
                return folder.id
            if any(item.name == name for item in (*siblings.items, *siblings.skipped)):
                raise DriveError(
                    f"Cannot create Drive folder {path!r}: that name is occupied."
                )
        created = self.drive.create_folder(parent_id, name)
        self.pending_cloud[created.id] = created
        folders[path] = created.id
        if path == prefix:
            self.scope_id = created.id
        elif not prefix or path.startswith(prefix + "/"):
            self.listing = replace(self.listing, items=(*self.listing.items, created))
        return created.id

    def recover_cloud_ancestor(self, folder: CloudItem) -> None:
        if folder.id in self.pending_cloud:
            return
        # An unindexed ancestor may have moved in with unreported descendants.
        # Index that subtree once so later feed replay need not recover it again.
        listing = self.drive.list_items(folder.id)
        self.pending_cloud.update(
            (item.id, item) for item in (folder, *listing.items, *listing.skipped)
        )

    def move(self, actions: list[Action], root_id: str) -> None:
        local_sources: dict[str, str] = {}
        for batch in _move_batches(actions):
            folders = self.cloud_folders(root_id)
            changes = [
                self.cloud_move(action, folders)
                for action in batch
                if action.target == "cloud"
            ]
            if changes:
                self.relocate_cloud(changes)
            for action in batch:
                if action.target == "local":
                    self.move_local(action, local_sources)
            if any(action.target == "local" for action in batch):
                self.local = scan_local(self.selection.labdata, self.options.prefix)
            self.checkpoint()

    def cloud_folders(self, root_id: str) -> dict[str, str]:
        folders = {
            path: item.id for path, item in self.cloud_paths().items() if item.is_dir
        }
        folders[""] = root_id
        if self.scope_id is not None:
            folders[self.options.prefix or ""] = self.scope_id
        return folders

    def cloud_move(self, action: Action, folders: dict[str, str]) -> DriveRelocation:
        item = action.cloud_item
        if item is None:
            raise ValueError(f"Cloud move has no identity: {action.path!r}")
        parent, _, name = action.path.rpartition("/")
        parent_id = self.ensure_cloud_folder(parent, folders)
        if parent_id == item.parent_id:
            return DriveRelocation(item.id, name)
        return DriveRelocation(item.id, name, item.parent_id, parent_id)

    def relocate_cloud(self, changes: list[DriveRelocation]) -> None:
        results = self.drive.relocate_many(changes)
        updated = {
            result.item_id: result.item for result in results if result.item is not None
        }
        self.pending_cloud.update(updated)
        self.listing = replace(
            self.listing,
            items=tuple(updated.get(item.id, item) for item in self.listing.items),
        )
        errors = [result.error for result in results if result.error is not None]
        if errors:
            self.checkpoint()
            raise DriveError(f"{len(errors)} Drive relocation(s) failed: {errors[0]}")

    def move_local(self, action: Action, moved: dict[str, str]) -> None:
        old = _move_source(action)
        parent = next((path for path in _ancestors(old) if path in moved), None)
        source = moved[parent] + old[len(parent) :] if parent else old
        target = self.selection.labdata / action.path
        target.parent.mkdir(parents=True, exist_ok=True)
        if os.path.lexists(target):
            raise FileExistsError(f"Move destination appeared after planning: {target}")
        os.rename(self.selection.labdata / source, target)
        if action.is_dir:
            moved[old] = action.path

    def create_folders(self, actions: list[Action], root_id: str) -> None:
        folders = self.cloud_folders(root_id)
        for action in sorted(actions, key=lambda a: a.path):
            if action.target == "cloud":
                self.ensure_cloud_folder(action.path, folders)
            else:
                (self.selection.labdata / action.path).mkdir(
                    parents=True, exist_ok=True
                )
        if any(action.target == "local" for action in actions):
            self.local = scan_local(self.selection.labdata, self.options.prefix)
        self.checkpoint()

    def transfer(self, copies: list[Action], root_id: str) -> None:
        uploads = [action for action in copies if action.target == "cloud"]
        if uploads and self.scope_id is None and self.options.prefix is not None:
            self.ensure_cloud_folder(self.options.prefix, self.cloud_folders(root_id))
            self.checkpoint()
        self.copy(uploads, upload=True)
        self.copy(
            [action for action in copies if action.target == "local"], upload=False
        )

    def copy(self, files: list[Action], *, upload: bool) -> None:
        if not files:
            return
        local = str(self.options.scope)
        remote = self.selection.remote_path(self.options.prefix)
        source, target = (local, remote) if upload else (remote, local)
        options = self.options
        binary = rclone.prepare_rclone(options.cache_dir)
        options.cache_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=options.cache_dir) as scratch:
            manifest = Path(scratch) / "paths"
            offset = len(options.prefix) + 1 if options.prefix else 0
            manifest.write_text(
                "".join(f"{item.path[offset:]}\n" for item in files),
                encoding="utf-8",
                newline="\n",
            )
            result = rclone.run_cli(
                binary,
                options.config_dir,
                [
                    "copy",
                    source,
                    target,
                    "--files-from-raw",
                    str(manifest),
                    "--ignore-times",
                    "--no-traverse",
                    "--copy-links=false",
                    "--links=false",
                    "--local-links=false",
                    "--cache-dir",
                    str(options.cache_dir / STATE_DIR / "runtime"),
                ],
            )
        if result.returncode:
            raise RuntimeError(
                f"rclone copy exited {result.returncode} ({source} -> {target})."
            )
        if upload:
            self.refresh_uploads(files)
        else:
            self.local = scan_local(self.selection.labdata, options.prefix)
        self.checkpoint()

    def align_mtimes(self, actions: list[Action]) -> None:
        for action in actions:
            if action.mtime_ms is None:
                raise ValueError(f"Missing timestamp for {action.path!r}")
            path = self.selection.labdata / action.path
            os.utime(
                path,
                ns=(path.lstat().st_atime_ns, action.mtime_ms * 1_000_000),
                follow_symlinks=False,
            )
        self.local = scan_local(self.selection.labdata, self.options.prefix)
        self.checkpoint()

    def delete(self, actions: list[Action]) -> None:
        trashed: set[str] = set()
        try:
            for action in sorted(actions, key=lambda a: (-a.path.count("/"), a.path)):
                if action.target == "cloud":
                    if action.cloud_item is None:
                        raise ValueError(
                            f"Cloud deletion has no identity: {action.path!r}"
                        )
                    self.drive.trash(action.cloud_item.id)
                    trashed.add(action.cloud_item.id)
                else:
                    path = self.selection.labdata / action.path
                    if action.is_dir:
                        path.rmdir()
                    else:
                        path.unlink()
        except (OSError, DriveError):
            self.finish_deletions(trashed)
            raise
        self.finish_deletions(trashed)

    def finish_deletions(self, trashed: set[str]) -> None:
        self.pending_cloud.update(dict.fromkeys(trashed))
        self.listing = replace(
            self.listing,
            items=tuple(item for item in self.listing.items if item.id not in trashed),
        )
        self.local = scan_local(self.selection.labdata, self.options.prefix)
        self.checkpoint()

    def refresh_uploads(self, files: Iterable[Action]) -> None:
        cloud = self.cloud_paths()
        uploaded = set()
        for item in files:
            parent, _, name = item.path.rpartition("/")
            folder_id = (
                self.scope_id
                if parent == (self.options.prefix or "")
                else cloud[parent].id
            )
            if folder_id is None:
                raise DriveError(f"Cannot find the Drive parent of {item.path!r}.")
            uploaded.add((folder_id, name))
        fresh = self.drive.list_children({parent for parent, _ in uploaded})
        matches = tuple(
            item for item in fresh.items if (item.parent_id, item.name) in uploaded
        )
        if (
            len(matches) != len(uploaded)
            or {(item.parent_id, item.name) for item in matches if not item.is_dir}
            != uploaded
        ):
            raise DriveError(
                "Drive could not confirm each uploaded file; rerun bisync to check it again."
            )
        retained: list[CloudItem] = []
        for item in self.listing.items:
            if (item.parent_id, item.name) in uploaded:
                self.pending_cloud[item.id] = None
            else:
                retained.append(item)
        self.pending_cloud.update((item.id, item) for item in matches)
        self.listing = replace(self.listing, items=(*retained, *matches))


def _ancestors(path: str) -> Iterable[str]:
    while "/" in path:
        path = path.rpartition("/")[0]
        yield path


def _keep_pending_ancestors(
    changes: StateChanges, baseline: Mapping[str, StateEntry]
) -> StateChanges:
    # A pending child still needs its old ancestor's identity to distinguish an
    # explicit move from the path change it inherited, including after a restart.
    if not changes.remove:
        return changes
    removed = set(changes.remove)
    retained = {
        ancestor
        for path in baseline.keys() - removed
        for ancestor in _ancestors(path)
        if ancestor in removed and baseline[ancestor].is_dir
    }
    retained_ids = {baseline[path].cloud_id for path in retained}
    return StateChanges(
        tuple(
            row
            for row in changes.upsert
            if row.path not in retained and row.cloud_id not in retained_ids
        ),
        tuple(path for path in changes.remove if path not in retained),
    )


def _move_source(action: Action) -> str:
    if action.previous_path is None:
        raise ValueError(f"Move has no source: {action.path!r}")
    return action.previous_path


def _move_batches(actions: list[Action]) -> Iterable[tuple[Action, ...]]:
    by_old = {
        (action.target, _move_source(action)): action
        for action in actions
        if action.is_dir
    }
    by_new = {
        (action.target, action.path): action for action in actions if action.is_dir
    }
    graph = TopologicalSorter[Action]()
    for action in actions:
        dependencies = (
            directory
            for path, index in ((_move_source(action), by_old), (action.path, by_new))
            for parent in _ancestors(path)
            if (directory := index.get((action.target, parent))) is not None
        )
        graph.add(action, *dependencies)
    graph.prepare()
    while graph.is_active():
        batch = graph.get_ready()
        yield batch
        graph.done(*batch)


def _action_label(action: Action) -> str:
    if action.kind == "copy":
        return "Upload" if action.target == "cloud" else "Download"
    return {"move": "Move", "mkdir": "Mkdir", "delete": "Delete", "mtime": "Mtime"}[
        action.kind
    ]


def _print_plan(plan: SyncPlan, *, dry_run: bool) -> None:
    if dry_run:
        print("Dry run: no changes")
    for action in plan.actions:
        path = repr(action.path)
        if action.previous_path is not None:
            path = f"{action.previous_path!r} -> {path}"
        print(f"{_action_label(action)} {action.target}: {path}")
    for conflict in plan.conflicts:
        print(
            f"Conflict {conflict.path!r}: local={conflict.local}; cloud={conflict.cloud}"
        )
    for skipped in plan.skipped:
        print(f"Skipped {skipped.path!r}: {skipped.reason}")


def _confirm_deletions(actions: list[Action], *, force: bool) -> bool:
    counts = Counter(action.target for action in actions)
    print(f"Deletions: local={counts['local']} cloud={counts['cloud']}")
    for action in actions[:20]:
        print(f"  {action.target}: {action.path!r}")
    if force:
        return True
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("Deletions declined: no terminal (use --force to apply).")
        return False
    try:
        return input(f"Delete {len(actions)} files? [y/N] ").strip().lower() == "y"
    except EOFError:
        return False


def _print_summary(plan: SyncPlan, *, declined: int) -> None:
    counts = Counter(map(_action_label, plan.actions))
    effects = " ".join(
        f"{kind.lower()}={counts[kind]}"
        for kind in ("Move", "Mkdir", "Upload", "Download", "Mtime", "Delete")
    )
    print(
        f"Summary: {effects} conflicts={len(plan.conflicts)} skipped={len(plan.skipped)} declined={declined}"
    )


def run_bisync(
    selection: SyncSettings, drive: DriveAccess, options: BisyncOptions
) -> int:
    """Scan and synchronize the selected PATH for validated roots with eligible Drive access.

    Print the plan and return 0 or 3 (unresolved conflicts or declined deletions).
    Filesystem, Drive, rclone or state failures raise for the CLI to report.
    """
    root_id, store, scope = _scan_drive(selection, drive, options)
    run = _Run(
        selection,
        options,
        drive,
        store,
        scope.folder_id,
        scope.listing,
        scan_local(selection.labdata, options.prefix),
        is_case_sensitive(selection.labdata, options.scope),
        scope.ancestors,
    )
    baseline = run.store.read(options.prefix)
    plan = run.plan(baseline)
    _print_plan(plan, dry_run=options.dry_run)
    declined = 0
    if not options.dry_run:
        run.save_state(plan.state, baseline)
        declined = _apply_plan(run, plan, root_id)
    _print_summary(plan, declined=declined)
    return 3 if plan.conflicts or declined else 0


def _scan_drive(
    selection: SyncSettings, drive: DriveAccess, options: BisyncOptions
) -> tuple[str, StateStore, CloudScope]:
    try:
        root_id = drive.resolve_folder(None)
        if root_id is None:
            raise DriveError("The configured Drive root does not exist.")
        store = StateStore(options.cache_dir, selection.labdata, root_id)
        scope = read_cloud_scope(
            drive, store, root_id, options.prefix, dry_run=options.dry_run
        )
    except DriveError as error:
        raise DriveError(f"{error} See docs/data-sync.md.") from error
    return root_id, store, scope


def _apply_plan(run: _Run, plan: SyncPlan, root_id: str) -> int:
    batches: dict[str, list[Action]] = defaultdict(list)
    for action in plan.actions:
        batches[action.kind].append(action)
    run.move(batches["move"], root_id)
    if directories := batches["mkdir"]:
        run.create_folders(directories, root_id)
    run.transfer(batches["copy"], root_id)
    if mtimes := batches["mtime"]:
        run.align_mtimes(mtimes)
    deletions = batches["delete"]
    if deletions:
        if not _confirm_deletions(deletions, force=run.options.force):
            return len(deletions)
        run.delete(deletions)
    return 0
