"""Convert Native major 3 runs to major 4, keeping a backup of each source."""

import argparse
import filecmp
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import h5py as h5
import numpy as np
from zcu_tools.datafile import Container, DataArray, JsonObject, load, save
from zcu_tools.datafile import container_models as v3_models
from zcu_tools.experiment import BaseResult
from zcu_tools.experiment.metadata import RunMetadataContent

from migrations import container_v3
from migrations.amp_rabi_native import AMP_RABI_V3, ONE_SHOT_NOTE
from migrations.native_specs import NATIVE_3_SPECS

SPECS = {spec.tag: spec for spec in NATIVE_3_SPECS}
# Conversion holds several copies of a run in memory at once.
MAX_BYTES = 2 * 1024**3


@dataclass(frozen=True)
class Outcome:
    """What happened to one data.h5.

    converted: replaced by major 4. convertible: a preview succeeded. skipped:
    the header is not major 3. failed: still major 3. reason explains the last
    two and is None for the others.
    """

    path: Path
    status: Literal["converted", "convertible", "skipped", "failed"]
    reason: str | None = None


def restore_result(stored: v3_models.Container) -> BaseResult:
    """Decode one major 3 run as the Result of its recorded experiment.

    Raise ValueError for an experiment without a declaration, content the
    declaration does not cover, or data the current Result cannot hold.
    """
    if "metadata" not in stored.docs:
        raise ValueError("/docs/metadata is missing")
    tag = RunMetadataContent(stored.docs["metadata"]).experiment
    if tag not in SPECS:
        raise ValueError(f"no major 3 declaration for experiment {tag!r}")
    spec = SPECS[tag]
    unknown = stored.vars.keys() - {str(v.data_variable) for v in spec.variables}
    unknown |= _run_value_names(stored.docs) - {v.wire_name for v in spec.run_values}
    if unknown:
        raise ValueError(f"content without a declaration: {sorted(unknown)}")
    return spec.restore(stored)


def convert_container(stored: v3_models.Container, result: BaseResult) -> Container:
    """Return the major 4 container for a run and its decoded Result, without I/O.

    The arrays are what the Result saves. All documents, opaque groups and root
    attributes are kept, except docs/run_values, whose entries are now arrays.
    A mean-only Amp Rabi run gets docs/native_v3_to_v4, which says that its shot
    counts are placeholders.
    """
    docs = {name: doc for name, doc in stored.docs.items() if name != "run_values"}
    tag = RunMetadataContent(stored.docs["metadata"]).experiment
    if tag == AMP_RABI_V3.tag and "iq_moments" not in stored.vars:
        docs["native_v3_to_v4"] = ONE_SHOT_NOTE
    return Container(
        vars=result.save(),
        docs=docs,
        groups=stored.groups,
        attrs=replace(stored.attrs, format_version="4.0"),
    )


def _run_value_names(docs: Mapping[str, JsonObject]) -> set[str]:
    values = docs.get("run_values", {}).get("values", {})
    if not isinstance(values, dict):
        raise ValueError("/docs/run_values/values: expected an object")
    return set(values)


def convert_file(source: Path, destination: Path) -> None:
    """Write source as a new major 4 file and check what the current Load reads.

    Raise ValueError for a source that cannot be converted and FileExistsError
    for an existing destination. A failed check removes the destination. The
    source is never changed.
    """
    stored = container_v3.load(source)
    result = restore_result(stored)
    converted = convert_container(stored, result)
    save(destination, converted)
    try:
        saved = load(destination)
        _check_same(saved, converted)
        type(result).load(saved.vars)
    except BaseException:
        destination.unlink()
        raise


def _check_same(saved: Container, converted: Container) -> None:
    if saved.vars.keys() != converted.vars.keys():
        raise ValueError("the saved arrays differ from the converted arrays")
    for name, expected in converted.vars.items():
        if not _same_array(saved.vars[name], expected):
            raise ValueError(f"/vars/{name}: saved values differ from the source")
    if saved.docs != converted.docs or saved.groups.keys() != converted.groups.keys():
        raise ValueError("the saved documents or groups differ from the source")


def _same_array(actual: DataArray, expected: DataArray) -> bool:
    numeric = expected.values.dtype.kind in "fc"
    return (
        actual.dims == expected.dims
        and actual.unit == expected.unit
        and np.array_equal(actual.values, expected.values, equal_nan=numeric)
    )


def convert_tree(
    root: Path, backup: Path | None, *, max_bytes: int = MAX_BYTES
) -> list[Outcome]:
    """Convert every major 3 data.h5 under root, one independent file at a time.

    Without backup this is a preview: each file is converted and checked in a
    temporary directory, and nothing under root changes. With backup, copy the
    source to the same relative path under backup, then replace it atomically.
    A rerun skips converted files. A file that is larger than max_bytes or
    cannot be converted stays as it was and is reported with its reason.
    """
    if backup is not None and backup.resolve().is_relative_to(root.resolve()):
        raise ValueError("the backup directory must be outside the converted tree")
    return [
        _convert_one(path, root, backup, max_bytes)
        for path in sorted(root.rglob("data.h5"))
    ]


def _convert_one(
    path: Path, root: Path, backup: Path | None, max_bytes: int
) -> Outcome:
    try:
        with h5.File(path, "r") as file:
            version = str(file.attrs.get("format_version"))
        if version.split(".")[0] != "3":
            return Outcome(path, "skipped", f"format_version is {version}")
        if (size := path.stat().st_size) > max_bytes:
            return Outcome(path, "failed", f"{size} bytes exceed {max_bytes}")
        if backup is None:
            with tempfile.TemporaryDirectory() as folder:
                convert_file(path, Path(folder) / path.name)
            return Outcome(path, "convertible")
        _replace_file(path, backup / path.relative_to(root))
        return Outcome(path, "converted")
    except (ValueError, OSError) as error:
        # One unreadable run must not stop the others; its source is unchanged.
        return Outcome(path, "failed", f"{type(error).__name__}: {error}")


def _replace_file(path: Path, kept: Path) -> None:
    converted = path.with_name(f"{path.name}.v4")
    try:
        # A killed run may have left its unfinished output under this name.
        converted.unlink(missing_ok=True)
        convert_file(path, converted)
        # An interrupted earlier run may have left an identical backup.
        if not kept.exists():
            kept.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, kept)
        if not filecmp.cmp(path, kept, shallow=False):
            raise FileExistsError(f"{kept} exists and differs from {path}")
        # Keep the measurement's modification time and permissions.
        shutil.copystat(path, converted)
        os.replace(converted, path)
    finally:
        converted.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    """Preview or convert a tree; return 1 if any run stays major 3."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory holding data.h5 files")
    parser.add_argument(
        "--backup",
        type=Path,
        help="replace the files, after copying each source under this directory",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=MAX_BYTES,
        help="leave larger files alone; converting needs several times this memory",
    )
    options = parser.parse_args(argv)
    outcomes = convert_tree(options.root, options.backup, max_bytes=options.max_bytes)
    for outcome in outcomes:
        if outcome.status == "failed":
            print(f"{outcome.path}: {outcome.reason}")
    for status in ("converted", "convertible", "skipped", "failed"):
        print(f"{status}: {sum(o.status == status for o in outcomes)}")
    return int(any(outcome.status == "failed" for outcome in outcomes))


if __name__ == "__main__":
    raise SystemExit(main())
