"""Rename historical import run directories, with read-only preview by default."""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from stat import S_ISREG

import h5py
from zcu_tools.resources.entry import (
    SaveContext,
    default_save_stem,
    validate_path_segment,
)

_RUN_ID = re.compile(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{6}")
_PRODUCER = "zcu_tools offline historical import"


def _candidate_dirs(runs: Path) -> list[Path]:
    """List matching immediate directories in name order without following links."""
    if runs.is_symlink():
        raise NotADirectoryError(f"{runs}: expected a directory, not a symlink")
    return sorted(
        path
        for path in runs.iterdir()
        if _RUN_ID.fullmatch(path.name) and not path.is_symlink() and path.is_dir()
    )


def _local_group(parent: h5py.Group, name: str) -> h5py.Group | None:
    """Return the named group only if stored in this file under parent."""
    if not isinstance(parent.get(name, getlink=True), h5py.HardLink):
        return None
    node = parent[name]
    return node if isinstance(node, h5py.Group) else None


def _text_attr(group: h5py.Group, key: str) -> str | None:
    """Read scalar text, leaving missing or nontext metadata to the caller."""
    value: object = group.attrs.get(key)
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return None
    return value if isinstance(value, str) else None


def _inspect_import(data: Path, run_id: str) -> tuple[str | None, list[str]]:
    """Return the experiment and all readable import identity violations."""
    if not S_ISREG(data.lstat().st_mode):
        return None, ["data.h5 must be a regular file"]
    problems: list[str] = []
    with h5py.File(data, "r") as handle:
        if _text_attr(handle, "producer") != _PRODUCER:
            problems.append(f"data.h5 producer must be {_PRODUCER!r}")
        groups = _local_group(handle, "groups")
        legacy = _local_group(groups, "legacy") if groups is not None else None
        if legacy is None:
            return None, [*problems, "data.h5 must contain a local groups/legacy group"]
        experiment = _text_attr(legacy, "experiment")
        if not experiment:
            problems.append("groups/legacy experiment must be nonempty text")
        if _text_attr(legacy, "run_id") != run_id:
            problems.append("groups/legacy run_id must match the directory name")
    return experiment, problems


def _destination(source: Path, experiment: str) -> Path:
    """Return the experiment's default save destination beside the source."""
    stem = default_save_stem(
        SaveContext(
            name=experiment,
            run_id=source.name,
            point=None,
            roles={},
            cfg=None,
            saved_at=datetime.now(UTC),
        )
    )
    validate_path_segment(stem, field="stem")
    return source.with_name(stem)


def _destination_exists(destination: Path) -> bool:
    """Check for an occupied name, including a dangling symlink."""
    try:
        destination.lstat()
    except FileNotFoundError:
        return False
    return True


def _check_run(source: Path) -> tuple[Path | None, list[str]]:
    """Check the candidate layout, import identity and destination before writes."""
    contents = {path.name for path in source.iterdir()}
    problems = [] if contents == {"data.h5"} else ["expected only data.h5"]
    if "data.h5" not in contents:
        return None, problems
    try:
        experiment, metadata_problems = _inspect_import(source / "data.h5", source.name)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        return None, [*problems, f"cannot read data.h5: {error}"]
    problems.extend(metadata_problems)
    if not experiment:
        return None, problems
    try:
        destination = _destination(source, experiment)
    except ValueError as error:
        return None, [*problems, f"invalid save stem: {error}"]
    try:
        occupied = _destination_exists(destination)
    except OSError as error:
        return None, [*problems, f"cannot check destination: {error}"]
    if occupied:
        problems.append(f"destination already exists: {destination.name}")
    return destination, problems


def _preflight(candidates: list[Path]) -> list[tuple[Path, Path]] | None:
    """Plan the batch, or report every candidate's problems and reject the batch."""
    plan: list[tuple[Path, Path]] = []
    failed = False
    for source in candidates:
        try:
            destination, problems = _check_run(source)
        except OSError as error:
            destination, problems = None, [str(error)]
        if problems:
            for problem in problems:
                print(f"{source}: {problem}", file=sys.stderr)
            failed = True
        elif destination is not None:
            plan.append((source, destination))
    return None if failed else plan


def _format_mapping(source: Path, destination: Path) -> str:
    return f"{source.name} -> {destination.name}"


def _apply(
    plan: list[tuple[Path, Path]], rename_run: Callable[[Path, Path], Path]
) -> int:
    """Rename in order, reporting completed moves and stopping at the first failure."""
    for source, destination in plan:
        mapping = _format_mapping(source, destination)
        try:
            if _destination_exists(destination):
                raise FileExistsError(f"destination already exists: {destination}")
            rename_run(source, destination)
        except OSError as error:
            print(f"Failed to rename {mapping}: {error}", file=sys.stderr)
            return 2
        print(mapping, flush=True)
    print(f"Total renamed: {len(plan)}")
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    rename_run: Callable[[Path, Path], Path] = Path.rename,
) -> int:
    """Read argv as one Database entry directory and optional --apply.

    None reads process arguments. Check only immediate run-ID directories under
    the entry's runs directory. Preview prints old and new names without writes;
    --apply renames each directory in place after the entire batch passes checks.
    rename_run receives source and destination paths. It atomically moves the
    run and returns its new path, or raises OSError. It defaults to Path.rename.

    Return 0 for success or no candidates, 1 for rejected candidates or
    existing destinations, and 2 for invalid entry paths or failed renames.
    On rename failure, retain and report completed moves. Invalid command syntax
    raises argparse SystemExit(2).
    """
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("entry")
    parser.add_argument("--apply", action="store_true")
    options = parser.parse_args(argv)

    runs = Path(options.entry) / "runs"
    try:
        candidates = _candidate_dirs(runs)
    except OSError as error:
        print(f"Cannot scan {runs}: {error}", file=sys.stderr)
        return 2
    plan = _preflight(candidates)
    if plan is None:
        return 1
    if not plan:
        print("No run directories to rename")
        return 0
    if options.apply:
        return _apply(plan, rename_run)
    for source, destination in plan:
        print(_format_mapping(source, destination))
    print(f"Total to rename: {len(plan)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
