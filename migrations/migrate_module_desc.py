"""Offline CLI for moving module descriptions in existing 2.x library files."""

import argparse
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock, Timeout
from pydantic import TypeAdapter
from ruamel.yaml import YAML, YAMLError
from zcu_tools.format_version import FormatVersion, validate_header
from zcu_tools.resources.context.library import MODULE_LIBRARY_FORMAT
from zcu_tools.resources.file_lock import lock_path_for
from zcu_tools.resources.upgrade_backup import upgrade_backup_path
from zcu_tools.utils.atomic import atomic_replace

from ._module_descriptions import DescriptionConflict, move_module_descriptions

_MAPPING = TypeAdapter(dict[str, object])
# Only grouped 2.x files hold desc; upgrade them to 3.x afterwards.
_LIBRARY_VERSION = FormatVersion(2, 1)
_MODULE_PARTITIONS = ("pulses", "readout", "reset", "gates")


@dataclass
class _FileChanges:
    moves: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)


def _convert_partition(
    partition: object, prefix: str, changes: _FileChanges
) -> dict[str, object]:
    entries = _MAPPING.validate_python(partition, strict=True)
    for name, entry in entries.items():
        if not isinstance(entry, dict):
            continue
        module: dict[object, object] = dict(entry)
        moves: list[str] = []
        try:
            move_module_descriptions(module, f"{prefix}.{name}", changes=moves)
        except DescriptionConflict as exc:
            changes.conflicts.append(str(exc))
            continue
        if moves:
            changes.moves.extend(moves)
            entries[name] = module
    return entries


def _plan(document: dict[str, object]) -> _FileChanges:
    changes = _FileChanges()
    components = _MAPPING.validate_python(document.get("components", {}), strict=True)
    for name, value in components.items():
        component = _MAPPING.validate_python(value, strict=True)
        for partition in _MODULE_PARTITIONS:
            if partition in component:
                component[partition] = _convert_partition(
                    component[partition], f"{name}.{partition}", changes
                )
        components[name] = component
    if changes.moves:
        document["components"] = components
    return changes


def _publish(
    path: Path, original: bytes, document: dict[str, object], backup_root: Path | None
) -> Path:
    backup = upgrade_backup_path(path, backup_root=backup_root)
    with TemporaryDirectory(dir=path.parent) as temp:
        candidate = Path(temp) / path.name
        with candidate.open("w", encoding="utf-8") as stream:
            YAML(typ="rt").dump(document, stream)
        candidate.chmod(path.stat().st_mode)
        backup.parent.mkdir(parents=True, exist_ok=True)
        stream = backup.open("xb")
        try:
            with stream:
                stream.write(original)
        except BaseException:
            backup.unlink()
            raise
        atomic_replace(candidate, path)
    return backup


def _process(path: Path, *, apply: bool, backup_root: Path | None) -> int:
    path = path.resolve()
    lock = FileLock(str(lock_path_for(path)), timeout=5) if apply else nullcontext()
    with lock:
        original = path.read_bytes()
        document = _MAPPING.validate_python(
            YAML(typ="rt").load(original.decode("utf-8")), strict=True
        )
        validate_header(
            document,
            expected_format=MODULE_LIBRARY_FORMAT,
            supported_version=_LIBRARY_VERSION,
            source=path,
        )
        changes = _plan(document)
        if changes.moves and apply:
            backup = _publish(path, original, document, backup_root)
            disposition = f"applied (backup: {backup})"
        elif changes.moves:
            disposition = "dry-run"
        elif changes.conflicts:
            disposition = "conflicts"
        else:
            disposition = "skipped"
        print(f"{path}: {disposition}")
        for item in (*changes.moves, *changes.conflicts):
            print(f"  {item}")
    return int(bool(changes.conflicts))


def main(argv: Sequence[str] | None = None) -> int:
    """Preview explicitly named library files, or back up and update with --apply.

    --backup-root overrides the normal project backup location and is required
    for standalone files when applying a change. Report each file and move.
    Report and leave conflicting entries intact; siblings can still be updated.
    Return 0 for previewed, applied or skipped files, 1 for conflicts, or 2 for
    input/I/O errors. Continue processing the remaining files on either failure.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", metavar="FILE", nargs="+", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--backup-root", type=Path)
    args = parser.parse_args(argv)
    status = 0
    for path in args.files:
        try:
            status = max(
                status, _process(path, apply=args.apply, backup_root=args.backup_root)
            )
        except (OSError, Timeout, ValueError, YAMLError) as exc:
            print(f"{path}: error: {exc}")
            status = 2
    return status


if __name__ == "__main__":
    raise SystemExit(main())
