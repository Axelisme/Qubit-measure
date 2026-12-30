"""Move the files of old result entries to the current entry layout."""

import argparse
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from uuid import UUID

from zcu_tools.resources.document_names import (
    ALIASES_FILENAME,
    LIBRARY_FILENAME,
    PARAMETERS_FILENAME,
)

from migrations.backup import keep_copy

_FOLDERS = {
    "predictors": "analysis/predictors",
    "dispersive": "analysis/dispersive",
    "t1_curve": "analysis/t1_curve",
    "fast_drag_designs": "analysis/fast_drag_designs",
    "records/components": "samples",
}
_LAYOUT = {
    PARAMETERS_FILENAME,
    LIBRARY_FILENAME,
    ALIASES_FILENAME,
    "points",
    "samples",
    "analysis",
    "workflows",
    "records",
}


@dataclass(frozen=True)
class Outcome:
    """What happened to one file, or to a top-level item outside the layout.

    moved: now at destination. movable: a preview found it. failed: still at
    path, and detail says why. kept: not part of the layout and left at path.
    destination is None only for kept.
    """

    path: Path
    destination: Path | None
    status: Literal["moved", "movable", "failed", "kept"]
    detail: str = ""


def move_entry(entry: Path, *, backup: Path | None = None) -> list[Outcome]:
    """Move the files of one entry directory to the current layout.

    File contents never change. Without backup nothing is written. With backup,
    each file is first copied there under its old path relative to entry, and
    old folders that end up empty are removed. A file whose destination exists
    fails and stays; the others still move, so a rerun continues.
    Raise ValueError if entry has no parameters.yaml or contains backup.
    Close programs that use the entry first.
    """
    check_arguments(entry, backup)
    outcomes = [
        _move(path, destination, backup / path.relative_to(entry) if backup else None)
        for path, destination in list(_old_files(entry))
    ]
    if backup is not None:
        for folder in _FOLDERS:
            _remove_empty(entry / folder)
    outcomes += [
        Outcome(path, None, "kept", "not part of the layout")
        for path in sorted(entry.iterdir())
        if path.name not in _LAYOUT and path.name not in _FOLDERS
    ]
    return outcomes


def check_arguments(entry: Path, backup: Path | None) -> None:
    """Raise ValueError for a directory that is no entry or that contains backup."""
    if not (entry / PARAMETERS_FILENAME).is_file():
        raise ValueError(f"{entry} is not a result entry: no {PARAMETERS_FILENAME}")
    if backup is not None and backup.resolve().is_relative_to(entry.resolve()):
        raise ValueError("the backup directory must be outside the entry")


def _old_files(entry: Path) -> Iterator[tuple[Path, Path]]:
    for old, new in _FOLDERS.items():
        for path in sorted((entry / old).rglob("*")):
            if path.is_file():
                yield path, entry / new / path.relative_to(entry / old)
    records = entry / "records"
    for path in sorted(records.glob("*")):
        if path.is_file() and not _belongs_to_ledger(path):
            yield path, records / "import" / path.name


def _belongs_to_ledger(path: Path) -> bool:
    """Tell the event ledger and its <event id>.json attachments from reports."""
    if path.name == "ledger.jsonl":
        return True
    try:
        UUID(path.stem)
    except ValueError:
        return False
    return path.suffix == ".json"


def _move(path: Path, destination: Path, kept: Path | None) -> Outcome:
    if destination.exists():
        return Outcome(path, destination, "failed", "the destination already exists")
    if kept is None:
        return Outcome(path, destination, "movable")
    try:
        keep_copy(path, kept)
        destination.parent.mkdir(parents=True, exist_ok=True)
        path.rename(destination)
    except OSError as error:
        # One file must not stop the others; it is still at its old path.
        return Outcome(path, destination, "failed", str(error))
    return Outcome(path, destination, "moved")


def _remove_empty(folder: Path) -> None:
    """Remove folder and its subfolders where no file is left."""
    if folder.is_symlink() or not folder.is_dir():
        return
    for child in folder.iterdir():
        _remove_empty(child)
    if not any(folder.iterdir()):
        folder.rmdir()


def main(argv: Sequence[str] | None = None) -> int:
    """Preview or move every given entry; return 1 if any file failed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "entries", nargs="+", type=Path, metavar="ENTRY", help="result entry directory"
    )
    parser.add_argument(
        "--backup",
        type=Path,
        help="move the files, after copying each one under this directory",
    )
    options = parser.parse_args(argv)
    entries: list[Path] = options.entries
    backups = [options.backup and options.backup / entry.name for entry in entries]
    for entry, backup in zip(entries, backups, strict=True):
        check_arguments(entry, backup)
    failed = False
    for entry, backup in zip(entries, backups, strict=True):
        for outcome in move_entry(entry, backup=backup):
            target = f" -> {outcome.destination}" if outcome.destination else ""
            print(f"{outcome.status}: {outcome.path}{target}")
            if outcome.detail:
                print(f"  {outcome.detail}")
            failed |= outcome.status == "failed"
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
