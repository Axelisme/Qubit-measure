"""Apply a PATH-scoped synchronization plan and checkpoint completed work."""

import os
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from . import rclone
from .cloud_index import read_cloud_scope
from .drive import (
    CloudItem,
    CloudListing,
    DriveAccess,
    DriveError,
    DriveRelocation,
    SkippedCloudItem,
)
from .local import LocalScan, is_case_sensitive, scan_local
from .names import filter_names, unique_cloud_folder
from .plan import Action, SyncPlan, plan_sync
from .settings import STATE_DIR, SyncSettings
from .state import StateChanges, StateEntry, StateStore


@dataclass(frozen=True)
class BisyncOptions:
    """Validated local scope and runtime options for one bisync invocation."""

    prefix: str | None  # Validated PATH relative to the roots; None selects both roots.
    scope: Path  # Absolute, possibly absent local PATH under the physical LabData root.
    config_dir: Path  # Directory holding the rclone account file.
    cache_dir: Path  # Tool cache for the verified rclone and transfer scratch.
    state_dir: Path  # Absolute directory whose bisync lock the caller holds.
    dry_run: bool  # Plan only, with no writes or prompts.
    force: bool  # Apply planned deletions without confirmation.
    verbose: bool = False  # List each planned action before applying changes.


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

    def ensure_cloud_folders(
        self, paths: Iterable[str], folders: dict[str, str]
    ) -> None:
        needed = set()
        for path in paths:
            while path not in folders and path not in needed:
                needed.add(path)
                path = path.rpartition("/")[0]
        levels: dict[int, list[str]] = defaultdict(list)
        for path in sorted(needed):
            levels[path.count("/")].append(path)
        for level in sorted(levels):
            parents = {path: folders[path.rpartition("/")[0]] for path in levels[level]}
            live = self.drive.list_children(set(parents.values()))
            children: dict[str, list[CloudItem | SkippedCloudItem]] = defaultdict(list)
            for item in (*live.items, *live.skipped):
                children[item.parent_id].append(item)
            for path, parent_id in parents.items():
                folders[path] = self.create_or_reuse_folder(
                    path, parent_id, children[parent_id]
                )

    def create_or_reuse_folder(
        self,
        path: str,
        parent_id: str,
        siblings: Iterable[CloudItem | SkippedCloudItem],
    ) -> str:
        # The live tree may already contain a folder created before a checkpoint.
        name = path.rpartition("/")[2]
        existing = unique_cloud_folder(
            siblings, name, case_sensitive=self.case_sensitive
        )
        indexed = self.scope_ancestors.get(path)
        if indexed is not None and (existing is None or existing.id != indexed):
            raise DriveError(f"Drive folder {path!r} changed since the index refresh.")
        folder = (
            existing
            if existing is not None
            else self.drive.create_folder(parent_id, name)
        )
        self.pending_cloud[folder.id] = folder
        prefix = self.options.prefix or ""
        if path == prefix:
            self.scope_id = folder.id
        elif not prefix or path.startswith(prefix + "/"):
            self.listing = replace(self.listing, items=(*self.listing.items, folder))
        elif existing is not None and indexed is None:
            self.recover_cloud_ancestor(folder)
        return folder.id

    def recover_cloud_ancestor(self, folder: CloudItem) -> None:
        # An unindexed ancestor may have moved in with unreported descendants.
        # Index that subtree once so later feed replay need not recover it again.
        listing = self.drive.list_items(folder.id)
        self.pending_cloud.update(
            (item.id, item) for item in (folder, *listing.items, *listing.skipped)
        )

    def move(self, batches: tuple[tuple[Action, ...], ...], root_id: str) -> None:
        for batch in batches:
            folders = self.cloud_folders(root_id)
            cloud_moves = [action for action in batch if action.target == "cloud"]
            self.ensure_cloud_folders(
                (action.path.rpartition("/")[0] for action in cloud_moves), folders
            )
            changes = [self.cloud_move(action, folders) for action in cloud_moves]
            if changes:
                self.relocate_cloud(changes)
            for action in batch:
                if action.target == "local":
                    self.move_local(action)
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
        parent_id = folders[parent]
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

    def move_local(self, action: Action) -> None:
        source = action.previous_path
        if source is None:
            raise ValueError(f"Move has no source: {action.path!r}")
        target = self.selection.labdata / action.path
        target.parent.mkdir(parents=True, exist_ok=True)
        if os.path.lexists(target):
            raise FileExistsError(f"Move destination appeared after planning: {target}")
        os.rename(self.selection.labdata / source, target)

    def create_folders(self, actions: list[Action], root_id: str) -> None:
        folders = self.cloud_folders(root_id)
        self.ensure_cloud_folders(
            (action.path for action in actions if action.target == "cloud"), folders
        )
        for action in sorted(actions, key=lambda a: a.path):
            if action.target == "local":
                (self.selection.labdata / action.path).mkdir(
                    parents=True, exist_ok=True
                )
        if any(action.target == "local" for action in actions):
            self.local = scan_local(self.selection.labdata, self.options.prefix)
        self.checkpoint()

    def transfer(self, copies: list[Action], root_id: str) -> None:
        uploads = [action for action in copies if action.target == "cloud"]
        if uploads and self.scope_id is None and self.options.prefix is not None:
            self.ensure_cloud_folders(
                (self.options.prefix,), self.cloud_folders(root_id)
            )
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
            direction = (
                "Uploading to Google Drive"
                if upload
                else "Downloading from Google Drive"
            )
            print(f"{direction}: files={len(files)}", flush=True)
            progress = (
                ["--progress", "--stats", "1s"]
                if sys.stdout.isatty() and sys.stderr.isatty()
                else ["--stats", "10s", "--stats-log-level", "NOTICE"]
            )
            result = rclone.run_cli(
                binary,
                options.config_dir,
                [
                    "copy",
                    source,
                    target,
                    *progress,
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


def _action_label(action: Action) -> str:
    if action.kind == "copy":
        return "Upload" if action.target == "cloud" else "Download"
    return {"move": "Move", "mkdir": "Mkdir", "delete": "Delete", "mtime": "Mtime"}[
        action.kind
    ]


def _print_actions(plan: SyncPlan) -> None:
    for action in plan.actions:
        path = repr(action.path)
        if action.previous_path is not None:
            path = f"{action.previous_path!r} -> {path}"
        print(f"{_action_label(action)} {action.target}: {path}")


def _print_plan(plan: SyncPlan, options: BisyncOptions) -> None:
    if options.dry_run:
        print("Dry run: no changes")
    if options.dry_run or options.verbose:
        _print_actions(plan)
    elif plan.actions:
        print(f"Sync plan: {_format_counts(plan, sizes=True)}")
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


def _format_counts(plan: SyncPlan, *, sizes: bool) -> str:
    counts = Counter(map(_action_label, plan.actions))
    suffix: dict[str, str] = {}
    if sizes:
        for target, kind in (("cloud", "Upload"), ("local", "Download")):
            amounts = [
                a.copy_bytes
                for a in plan.actions
                if a.kind == "copy" and a.target == target
            ]
            known = [n for n in amounts if n is not None]
            if known:
                extra = " + unknown" if len(known) < len(amounts) else ""
                suffix[kind] = f" ({sum(known):,} bytes{extra})"
    effects = " ".join(
        f"{kind.lower()}={counts[kind]}{suffix.get(kind, '')}"
        for kind in ("Move", "Mkdir", "Upload", "Download", "Mtime", "Delete")
    )
    return f"{effects} conflicts={len(plan.conflicts)} skipped={len(plan.skipped)}"


def _print_summary(plan: SyncPlan, *, declined: int) -> None:
    print(f"Summary: {_format_counts(plan, sizes=False)} declined={declined}")


def run_bisync(
    selection: SyncSettings, drive: DriveAccess, options: BisyncOptions
) -> int:
    """Scan and synchronize the selected PATH for validated roots with eligible Drive access.

    The caller holds the bisync lock in options.state_dir. Print action counts
    to stdout before applying changes, or list actions for dry_run or verbose.
    Each transfer announces its direction on stdout. With both output streams
    on terminals, rclone displays live progress; otherwise it logs periodic
    NOTICE statistics to stderr under default logging settings.
    Return 0 or 3 (unresolved conflicts or declined deletions).
    Filesystem, Drive, rclone or state failures raise for the CLI to report.
    """
    try:
        root_id = drive.resolve_folder(None)
        if root_id is None:
            raise DriveError("The configured Drive root does not exist.")
        store = StateStore(options.state_dir, selection.labdata, root_id)
        baseline = store.read(options.prefix)
        case_sensitive = is_case_sensitive(selection.labdata, options.scope)
        scope = read_cloud_scope(
            drive,
            store,
            root_id,
            options.prefix,
            dry_run=options.dry_run,
            case_sensitive=case_sensitive,
        )
    except DriveError as error:
        raise DriveError(f"{error} See docs/data-sync.md.") from error
    run = _Run(
        selection,
        options,
        drive,
        store,
        scope.folder_id,
        scope.listing,
        scan_local(selection.labdata, options.prefix),
        case_sensitive,
        scope.ancestors,
    )
    plan = run.plan(baseline)
    _print_plan(plan, options)
    declined = 0
    if not options.dry_run:
        run.save_state(plan.state, baseline)
        declined = _apply_plan(run, plan, root_id)
    _print_summary(plan, declined=declined)
    return 3 if plan.conflicts or declined else 0


def _apply_plan(run: _Run, plan: SyncPlan, root_id: str) -> int:
    batches: dict[str, list[Action]] = defaultdict(list)
    for action in plan.actions:
        batches[action.kind].append(action)
    run.move(plan.move_batches, root_id)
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
