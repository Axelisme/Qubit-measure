"""Preview or separately save historical Zigzag gain runs. No runtime fallback."""

import argparse
import stat
import warnings
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray
from pydantic import TypeAdapter
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.datafile import (
    ContainerV4,
    DataArray,
    FormatError,
    JsonObject,
    Variable,
    load,
    read_variable,
    save_v4,
)
from zcu_tools.experiment import CfgUnavailableWarning, RunSpec, restore_run
from zcu_tools.experiment.metadata import RunMetadataContent

from migrations.container_v3 import read_doc


class _GainResult(Protocol):
    """The typed gain constructor owns the destination's array names and units."""

    def __init__(
        self,
        *,
        times: NDArray[np.int64],
        values: NDArray[np.float64],
        signals: NDArray[np.complex128],
    ) -> None: ...

    def save(self) -> dict[str, DataArray]: ...


@dataclass
class _Report:
    """Per-file CLI report; earlier findings survive failures in later stages."""

    source: Path
    source_tag: str | None = None
    data_status: Literal["not_checked", "unsupported", "recognized"] = "not_checked"
    values_checked: bool = False
    cfg_status: Literal[
        "not_checked",
        "missing",
        "invalid",
        "unsupported",
        "unresolved",
        "recognized",
        "available",
        "unavailable",
    ] = "not_checked"
    cfg_issue: str | None = None
    target_tag: str | None = None
    destination: Path | None = None
    status: Literal["failed", "unsupported", "pending", "ready", "converted"] = "failed"
    reason: str | None = None


def _historical_signal(report: _Report) -> tuple[Variable, NDArray[np.int64]] | None:
    """Select only the historical signal, checking layout and lossless counts."""
    try:
        signal = read_variable(report.source, "signal")
    except KeyError:
        report.data_status = "unsupported"
        report.status = "unsupported"
        report.reason = "historical layout requires /vars/signal"
        return None
    axes = tuple((axis.name, axis.unit, axis.values.dtype.name) for axis in signal.axes)
    if (
        axes != (("Sweep value", "a.u.", "float64"), ("Times", "a.u.", "float64"))
        or signal.unit != "a.u."
        or signal.values.dtype.name != "complex128"
        or not all(signal.values.shape)
    ):
        report.data_status = "unsupported"
        report.status = "unsupported"
        report.reason = "unsupported /vars/signal layout, units or dtypes"
        return None

    report.data_status = "recognized"
    gain, times = signal.axes
    counts = times.values
    # The exclusive upper bound is exact in float64; int64.max is not.
    if not np.all(
        np.isfinite(counts)
        & (counts >= 0)
        & (counts < float(2**63))
        & (counts == np.trunc(counts))
    ):
        report.reason = "/vars/signal: Times must be lossless nonnegative int64 counts"
    elif not np.all(np.isfinite(gain.values)):
        report.reason = "/vars/signal: Sweep value coordinates must be finite"
    else:
        report.values_checked = True
        return signal, counts.astype(np.int64)
    report.status = "unsupported"
    return None


def _recognize_gain(report: _Report) -> bool:
    """Use only historical identity and sweep keys; leave envelope validation to Load."""
    try:
        doc = read_doc(report.source, "cfg")
    except KeyError as error:
        report.cfg_status = "missing"
        report.status = "pending"
        report.reason = str(error)
        return False
    except FormatError:
        report.cfg_status = "invalid"
        raise

    family = doc.get("cfg_type")
    version = doc.get("schema_version")
    major = version.partition(".")[0] if isinstance(version, str) else ""
    if (
        not isinstance(family, str)
        or not family
        or not major.isascii()
        or not major.isdigit()
    ):
        report.cfg_status = "invalid"
        report.reason = (
            "/docs/cfg: missing or invalid historical cfg type or schema major"
        )
        return False
    if family != "LegacyLabberCfg" or major.lstrip("0") != "1":
        report.cfg_status = "unsupported"
        report.status = "unsupported"
        report.reason = "/docs/cfg: only LegacyLabberCfg 1.x is supported"
        return False

    values = doc.get("values")
    if not isinstance(values, dict):
        report.cfg_status = "invalid"
        report.reason = "/docs/cfg: expected object at values"
        return False
    sweep = values.get("sweep")
    axis = _unique_sweep_axis(sweep) if isinstance(sweep, dict) else None
    if axis == "gain":
        report.cfg_status = "recognized"
        return True
    if axis is None:
        report.cfg_status = "unresolved"
        report.status = "pending"
        report.reason = "/docs/cfg: expected unique historical sweep.gain evidence"
    else:
        report.cfg_status = "unsupported"
        report.status = "unsupported"
        report.reason = f"/docs/cfg: historical sweep.{axis} is not a gain sweep"
    return False


type _SweepAxis = Literal["gain", "freq", "length"]


def _unique_sweep_axis(sweep: JsonObject) -> _SweepAxis | None:
    """Require exactly one non-null historical axis with a nonempty descriptor."""
    historical_axes: tuple[_SweepAxis, ...] = ("gain", "freq", "length")
    present: list[_SweepAxis] = [
        key for key in historical_axes if sweep.get(key) is not None
    ]
    if len(present) != 1:
        return None
    key = present[0]
    descriptor = sweep[key]
    return key if isinstance(descriptor, dict) and descriptor else None


def _plan[ResultT: _GainResult, CfgT: ConfigBase](
    report: _Report, output_dir: Path, spec: RunSpec[ResultT, CfgT]
) -> ContainerV4 | None:
    """Recognize by selective reads before validating the complete new Run."""
    metadata = RunMetadataContent(read_doc(report.source, "metadata"))
    report.source_tag = metadata.experiment
    legacy_tag = "twotone/ge/zigzag_sweep"
    if report.source_tag != legacy_tag:
        report.status = "unsupported"
        report.reason = f"not the historical {legacy_tag} experiment"
        return None
    checked = _historical_signal(report)
    if checked is None or not _recognize_gain(report):
        return None
    report.target_tag = spec.tag

    # Full Load is a publication condition, not a prerequisite for recognition.
    stored = load(report.source)
    signal, counts = checked
    result = spec.result_type(
        times=counts, values=signal.axes[0].values, signals=signal.values.T
    )
    output = ContainerV4(
        vars=result.save(),
        attrs=replace(stored.attrs, format_version="4.0"),
        groups={},
        docs={
            **stored.docs,
            "metadata": {**stored.docs["metadata"], "experiment": spec.tag},
        },
    )
    destination = _validate_output(output, output_dir, report, spec)
    report.destination = destination
    report.status = "ready"
    return output


def _validate_output[ResultT: _GainResult, CfgT: ConfigBase](
    output: ContainerV4,
    output_dir: Path,
    report: _Report,
    spec: RunSpec[ResultT, CfgT],
) -> Path:
    """Validate the complete typed Load contract and report its historical cfg result."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CfgUnavailableWarning)
        try:
            restored = restore_run(output, spec=spec)
        except ValueError as error:
            # The owner's validation locates envelope errors at the cfg paths.
            if str(error).startswith(("/docs/cfg:", "/cfg:")):
                report.cfg_status = "invalid"
            raise
    report.cfg_issue = restored.cfg_issue
    report.cfg_status = "available" if report.cfg_issue is None else "unavailable"
    metadata = RunMetadataContent(restored.record.metadata)
    # load_run also projects the complete historical snapshot.
    _ = metadata.snapshot
    return output_dir / metadata.run_id / "data.h5"


def _check_destination(destination: Path) -> None:
    """Reject existing leaves and non-directory or symlink ancestors."""
    for path in (*reversed(destination.parents), destination):
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            continue
        if path == destination:
            raise FileExistsError(f"destination already exists: {path}")
        if not stat.S_ISDIR(mode):
            raise NotADirectoryError(f"destination ancestor is not a directory: {path}")


def _batch_has_conflicts(reports: Sequence[_Report]) -> bool:
    """Mark every duplicate destination or existing-path conflict before writing."""
    counts = Counter(row.destination for row in reports if row.destination is not None)
    conflict = False
    for row in reports:
        destination = row.destination
        if destination is None:
            continue
        try:
            if counts[destination] > 1:
                raise FileExistsError(
                    f"duplicate run_id in this batch: {destination.parent.name}"
                )
            _check_destination(destination)
        except OSError as error:
            row.status = "failed"
            row.reason = str(error)
            conflict = True
    return conflict


def _publish(plans: Sequence[tuple[_Report, ContainerV4]]) -> bool:
    """Publish a preflighted batch without replacing existing files; stop on error."""
    for row, output in plans:
        destination = row.destination
        if destination is None:
            raise ValueError("publication requires a planned destination")
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            save_v4(destination, output)  # ADR-0063: never replace an existing file.
        except (OSError, ValueError) as error:
            row.status = "failed"
            row.reason = str(error)
            return False
        row.status = "converted"
    return True


def main[ResultT: _GainResult, CfgT: ConfigBase](
    argv: Sequence[str] | None = None,
    *,
    spec: RunSpec[ResultT, CfgT] | None = None,
) -> int:
    """Plan explicit source paths from argv (or sys.argv) and print JSON rows.

    --output-dir selects an output tree; --write publishes ready files there.
    Without --write nothing is created. Conflicts block all writes; an error
    during publication stops later writes without rolling back converted files.
    Existing files and ledgers are not changed. spec selects the current
    gain declaration. Its Result accepts times, values and signals. None uses
    the installed lab declaration.
    Return 2 for destination conflicts or write errors, 1 if any source could
    not be planned, and 0 otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("sources", nargs="+", type=Path)
    args = parser.parse_args(argv)
    output_dir: Path = args.output_dir.resolve()
    if spec is None:
        from zcu_lab.v2.twotone.zigzag_scan.gain import ZigZagScanGainExp

        return _run_batch(
            args.sources, output_dir, ZigZagScanGainExp.RUN_SPEC, write=args.write
        )
    return _run_batch(args.sources, output_dir, spec, write=args.write)


def _run_batch[ResultT: _GainResult, CfgT: ConfigBase](
    sources: Sequence[Path],
    output_dir: Path,
    spec: RunSpec[ResultT, CfgT],
    *,
    write: bool,
) -> int:
    """Plan all specified sources, checking collisions before the first write."""
    reports: list[_Report] = []
    plans: list[tuple[_Report, ContainerV4]] = []
    for source in sources:
        report = _Report(source=source)
        reports.append(report)
        try:
            output = _plan(report, output_dir, spec)
        except (KeyError, OSError, RuntimeError, ValueError, TypeError) as error:
            report.reason = str(error)
        else:
            if output is not None:
                plans.append((report, output))
    if _batch_has_conflicts(reports) or (write and not _publish(plans)):
        code = 2
    else:
        code = int(len(plans) != len(reports))
    print(TypeAdapter(list[_Report]).dump_json(reports, indent=2).decode())
    return code


if __name__ == "__main__":
    raise SystemExit(main())
