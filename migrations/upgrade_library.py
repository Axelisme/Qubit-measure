"""Offline CLI that upgrades one entry's 2.x library files to component.name keys."""

import argparse
import re
import sys
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

from filelock import FileLock, Timeout
from ruamel.yaml import YAML, YAMLError
from ruamel.yaml.comments import CommentedMap
from zcu_tools.format_version import FormatVersion, VersionError, validate_header
from zcu_tools.resources.context.library import (
    MODULE_LIBRARY_FORMAT,
    MODULE_LIBRARY_VERSION,
    MODULE_LIBRARY_VERSION_TEXT,
    ModuleLibrary,
    split_library_key,
)
from zcu_tools.resources.document_names import LIBRARY_FILENAME, PARAMETERS_FILENAME
from zcu_tools.resources.file_lock import lock_path_for
from zcu_tools.resources.upgrade_backup import upgrade_backup_path

from ._module_descriptions import DescriptionConflict, move_module_descriptions
from ._yaml_replacement import replace_yaml

_GROUPED_VERSION = FormatVersion(2, 1)
_GROUPED_KEY = re.compile(r"([^.]+)\.(pulses|readout|reset|gates|waveforms)\.([^.]+)")
_MODULE_GROUPS = ("pulses", "readout", "reset", "gates")
# User text and asset names; every other string shaped like a key is a reference.
_NOT_REFERENCES = ("metadata", "label", "data")


@dataclass
class _Keys:
    """Choose each grouped key's new name within one global or point file set."""

    renames: Mapping[str, str]
    # New key to the grouped keys that became it; two grouped keys are a clash.
    sources: dict[str, set[str]] = field(default_factory=dict)
    # Grouped keys written with an $alias, whose component is unknown here.
    aliased: set[str] = field(default_factory=set)
    # Keys of a library that an earlier, interrupted run already upgraded.
    upgraded: set[str] = field(default_factory=set)

    def flatten(self, key: str) -> str | None:
        """Return the new key, or None when key is not a grouped library key.

        An $alias key keeps its alias. If a rename concerns an entry with the
        same group and name, the alias target decides the result, so raise
        ValueError instead of guessing.
        """
        match = _GROUPED_KEY.fullmatch(key)
        if match is None:
            return None
        component, group, name = match.groups()
        if component.startswith("$"):
            if any(old.endswith(f".{group}.{name}") for old in self.renames):
                raise ValueError(
                    f"{key}: write the component name instead of the alias, then retry"
                )
            self.aliased.add(key)
            return f"{component}.{name}"
        new = self.renames.get(key, f"{component}.{name}")
        self.sources.setdefault(new, set()).add(key)
        return new

    def clashes(self) -> list[str]:
        """List new keys that would name more than the one entry they name now."""
        problems = [
            f"{new}: used by {' and '.join(sorted(old))}; "
            f"choose another name with --rename {max(old)}={new}_2"
            for new, old in sorted(self.sources.items())
            if len(old) > 1
        ]
        for key in sorted(self.aliased):
            _, group, name = key.split(".")
            # If the alias means this component, the slot is dangling today.
            others = sorted(
                old
                for new, olds in self.sources.items()
                for old in olds
                if split_library_key(new)[1] == name and old.split(".")[1] != group
            )
            if others:
                problems.append(
                    f"{key}: could start naming {' or '.join(others)}; "
                    "write the component name instead of the alias, then retry"
                )
        return problems


@dataclass
class _File:
    """One document, its original bytes and the changes planned for it."""

    path: Path
    original: bytes
    document: dict[str, object]
    changes: list[str] = field(default_factory=list)


def _mapping(value: object, where: str) -> dict[str, object]:
    """Return value itself, so that its YAML comments survive; reject other shapes."""
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{where}: expected a mapping with text keys")
    return value


def _read(path: Path) -> _File:
    original = path.read_bytes()
    yaml = YAML(typ="rt")
    yaml.preserve_quotes = True
    try:
        document: object = yaml.load(original.decode("utf-8"))
    except (UnicodeDecodeError, YAMLError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return _File(path, original, _mapping(document, str(path)))


def _rewrite_references(node: object, path: str, keys: _Keys, file: _File) -> None:
    """Replace grouped keys inside one entry, in place."""
    if isinstance(node, list):
        for index, item in enumerate(node):
            _rewrite_references(item, f"{path}.{index}", keys, file)
    if not isinstance(node, dict):
        return
    for part, value in list(node.items()):
        if part in _NOT_REFERENCES:
            continue
        if not isinstance(value, str):
            _rewrite_references(value, f"{path}.{part}", keys, file)
        else:
            _rewrite_reference(node, part, value, path, keys, file)


def _rewrite_reference(
    node: dict[str, object], part: str, value: str, path: str, keys: _Keys, file: _File
) -> None:
    """Replace node[part], currently value, if value is a grouped key."""
    if (new := keys.flatten(value)) is not None:
        node[part] = new
        file.changes.append(f"{path}.{part}: {value} -> {new}")


def _is_grouped(file: _File) -> bool:
    """Return True for a 2.x library and False for the current major version."""
    try:
        validate_header(
            file.document,
            expected_format=MODULE_LIBRARY_FORMAT,
            supported_version=MODULE_LIBRARY_VERSION,
            source=file.path,
        )
    except VersionError:
        validate_header(
            file.document,
            expected_format=MODULE_LIBRARY_FORMAT,
            supported_version=_GROUPED_VERSION,
            source=file.path,
        )
        return True
    return False


def _flatten_library(file: _File, keys: _Keys) -> list[str]:
    """Drop the group level from every component; return entries that block it."""
    problems: list[str] = []
    components = _mapping(
        file.document.get("components", {}), f"{file.path}: components"
    )
    for component, value in components.items():
        groups = _mapping(value, f"{file.path}: {component}")
        # Copying ca.items keeps comments that ruamel stores beside each key.
        entries = CommentedMap()
        for group, raw in groups.items():
            named = _mapping(raw, f"{file.path}: {component}.{group}")
            for name, entry in named.items():
                old = f"{component}.{group}.{name}"
                new = keys.flatten(old)
                if new is None:
                    raise ValueError(f"{file.path}: {old} is not a 2.x library key")
                if group in _MODULE_GROUPS and _has_description(entry, old):
                    problems.append(
                        f"{old}: move desc first with python -m "
                        f"migrations.migrate_module_desc {file.path}"
                    )
                file.changes.append(f"{old} -> {new}")
                _rewrite_references(entry, old, keys, file)
                entries[split_library_key(new)[1]] = entry
                if isinstance(raw, CommentedMap) and name in raw.ca.items:
                    entries.ca.items[split_library_key(new)[1]] = raw.ca.items[name]
        components[component] = entries
    if file.document.pop("provenance", None) is not None:
        file.changes.append("provenance: removed; the program already ignores it")
    old_version = file.document["format_version"]
    file.document["format_version"] = MODULE_LIBRARY_VERSION_TEXT
    file.changes.append(
        f"format_version: {old_version} -> {MODULE_LIBRARY_VERSION_TEXT}"
    )
    return problems


def _has_description(entry: object, path: str) -> bool:
    if not isinstance(entry, dict):
        return False
    moves: list[str] = []
    try:
        move_module_descriptions(dict(entry), path, changes=moves)
    except DescriptionConflict:
        return True
    return bool(moves)


def _plan_directory(
    directory: Path, renames: Mapping[str, str]
) -> tuple[list[_File], _Keys, list[str]]:
    """Plan one global or point directory; its slots only name its own library."""
    keys = _Keys(renames)
    files: list[_File] = []
    problems: list[str] = []
    if (directory / LIBRARY_FILENAME).exists():
        library = _read(directory / LIBRARY_FILENAME)
        if _is_grouped(library):
            problems.extend(_flatten_library(library, keys))
        else:
            current = ModuleLibrary(library.path).snapshot()
            keys.upgraded.update(current.module_keys(), current.waveform_keys())
        files.append(library)
    if (directory / PARAMETERS_FILENAME).exists():
        parameters = _read(directory / PARAMETERS_FILENAME)
        components = parameters.document.get("components")
        for component, value in (
            components.items() if isinstance(components, dict) else ()
        ):
            if not isinstance(value, dict) or value.get("module") is None:
                continue
            where = f"{component}.module"
            slots = _mapping(value["module"], f"{parameters.path}: {where}")
            for slot, key in slots.items():
                if isinstance(key, str):
                    _rewrite_reference(slots, slot, key, where, keys, parameters)
        files.append(parameters)
    problems.extend(keys.clashes())
    return files, keys, [f"{directory}: {problem}" for problem in problems]


def _parse_renames(values: Sequence[str]) -> dict[str, str]:
    renames: dict[str, str] = {}
    for value in values:
        old, separator, new = value.partition("=")
        match = _GROUPED_KEY.fullmatch(old)
        if not separator or match is None or old in renames:
            raise ValueError(
                f"--rename {value!r}: expected each Q1.waveforms.old=Q1.new once"
            )
        if split_library_key(new)[0] != match[1]:
            raise ValueError(f"--rename {value!r}: keep the component name")
        renames[old] = new
    return renames


def _plan_entry(
    directories: Sequence[Path], renames: Mapping[str, str]
) -> tuple[list[_File], list[str]]:
    """Return the files to change and the problems that block the whole entry."""
    plans = [_plan_directory(directory, renames) for directory in directories]
    used = {
        old for _, keys, _ in plans for olds in keys.sources.values() for old in olds
    }
    upgraded = {key for _, keys, _ in plans for key in keys.upgraded}
    if unknown := sorted(
        old for old, new in renames.items() if old not in used and new not in upgraded
    ):
        raise ValueError(f"--rename names no entry here: {', '.join(unknown)}")
    changed = [file for files, _, _ in plans for file in files if file.changes]
    return changed, [problem for _, _, found in plans for problem in found]


def _upgrade(
    entry: Path, renames: Mapping[str, str], *, apply: bool, backup_root: Path | None
) -> int:
    if not (entry / PARAMETERS_FILENAME).is_file():
        raise ValueError(f"{entry}: not an entry directory with {PARAMETERS_FILENAME}")
    points = sorted(path for path in (entry / "points").glob("*") if path.is_dir())
    directories = [entry, *points]
    with ExitStack() as locks:
        for directory in directories if apply else ():
            for name in (LIBRARY_FILENAME, PARAMETERS_FILENAME):
                if (directory / name).exists():
                    lock = FileLock(str(lock_path_for(directory / name)), timeout=5)
                    locks.enter_context(lock)
        changed, problems = _plan_entry(directories, renames)
        for file in changed:
            print("\n  ".join([str(file.path), *file.changes]))
        if problems:
            print("\n  ".join(["Not upgraded; nothing was written:", *problems]))
            return 1
        if not changed:
            print(f"{entry}: already {MODULE_LIBRARY_VERSION_TEXT}")
        elif not apply:
            print("Preview only; add --apply to back up and replace these files.")
        else:
            # Choose every location first: a refused one must not leave a half-done entry.
            backups = [
                upgrade_backup_path(file.path, backup_root=backup_root)
                for file in changed
            ]
            for file, backup in zip(changed, backups, strict=True):
                replace_yaml(file.path, file.original, file.document, backup=backup)
                print(f"{file.path}: applied (backup: {backup})")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Preview one entry's upgrade, or back up and replace its files with --apply.

    Cover library.yaml and parameters.yaml of the entry and of every point:
    Q1.pulses.pi_amp becomes Q1.pi_amp in entry names, references between
    entries and module slots. If two entries would share a name, list them and
    write nothing; --rename Q1.waveforms.pi=Q1.pi_flat picks another name.
    --backup-root overrides the backup location and is required for an entry
    outside a result directory; name it *-backup, or a retry is refused once it
    holds a backup. Files are replaced one by one; after an I/O failure run the
    same command again to finish the rest.
    Return 0 for a preview, an upgrade or an entry that is already current,
    1 when entries block the upgrade, or 2 for bad input or I/O errors.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", metavar="ENTRY", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--rename", metavar="OLD=NEW", action="append", default=[])
    parser.add_argument("--backup-root", type=Path)
    args = parser.parse_args(argv)
    try:
        return _upgrade(
            args.entry.resolve(),
            _parse_renames(args.rename),
            apply=args.apply,
            backup_root=args.backup_root,
        )
    except (OSError, Timeout, ValueError) as exc:
        print(f"library upgrade failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
