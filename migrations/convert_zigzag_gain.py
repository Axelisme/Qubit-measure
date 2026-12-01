"""Preview or separately save historical Zigzag gain runs. No runtime fallback."""

import argparse
import stat
import warnings
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from pydantic import TypeAdapter
from zcu_tools.datafile import Container, FormatError, inspect, load, read_doc, save
from zcu_tools.experiment import CfgSnapshot, CfgUnavailableWarning, restore_run
from zcu_tools.experiment.metadata import RunMetadataContent, validate_cfg_snapshot

from zcu_lab.v2.twotone.zigzag_scan.gain import ZigZagScanGainExp

_LEGACY_TAG = "twotone/ge/zigzag_sweep"
_SPEC = ZigZagScanGainExp.AXES_SPEC


@dataclass
class _Report:
    """Per-file CLI report; earlier findings survive failures in later stages."""

    source: Path
    experiment: str | None = None
    data_status: str = "not_checked"
    values_checked: bool = False
    cfg_status: str = "not_checked"
    cfg_issue: str | None = None
    target_tag: str | None = None
    destination: Path | None = None
    status: str = "pending"
    reason: str | None = None


def _check_layout(source: Path) -> None:
    """Require the historical NumPy axis order, units and numeric representations."""
    variables = inspect(source).vars
    signal = variables.get("signal")
    if signal is None or str(_SPEC.data_variable) in variables:
        raise ValueError("historical layout requires /vars/signal without /vars/data")
    axes = tuple(
        (axis.name, axis.unit, axis.values.dtype.kind, axis.values.itemsize)
        for axis in signal.axes
    )
    if (
        axes != (("Sweep value", "a.u.", "f", 8), ("Times", "a.u.", "f", 8))
        or signal.unit != "a.u."
        or signal.dtype.kind != "c"
        or signal.dtype.itemsize != 16
        or not all(signal.shape)
    ):
        raise ValueError("unsupported /vars/signal layout, units or dtypes")


def _transpose(stored: Container) -> Container:
    """Build the current variable without altering IQ, gain or opaque content."""
    variables = dict(stored.vars)
    old = variables.pop("signal")
    gain, times = old.axes
    counts = times.values
    # The exclusive upper bound is exact in float64; int64.max is not.
    if not np.all(
        np.isfinite(counts)
        & (counts >= 0)
        & (counts < float(2**63))
        & (counts == np.trunc(counts))
    ):
        raise ValueError(
            "/vars/signal: Times must be lossless nonnegative int64 counts"
        )
    if not np.all(np.isfinite(gain.values)):
        raise ValueError("/vars/signal: Sweep value coordinates must be finite")
    variables[str(_SPEC.data_variable)] = replace(
        old,
        values=old.values.T,
        axes=(times._replace(values=counts.astype(np.int64)), gain),
    )
    return replace(stored, vars=variables)


def _load_source(report: _Report) -> Container:
    """Distinguish unreadable cfg from other errors in a strict full load."""
    try:
        return load(report.source)
    except FormatError:
        try:
            read_doc(report.source, "cfg")
        except KeyError:
            report.cfg_status = "missing"
        except FormatError:
            report.cfg_status = "invalid"
        raise


def _require_legacy_gain(stored: Container, report: _Report) -> None:
    """Identify gain using stored sweep keys, then validate the original envelope."""
    doc = stored.docs.get("cfg")
    if doc is None:
        report.cfg_status = "missing"
        raise ValueError("/docs/cfg: missing document")
    values = doc.get("values")
    sweep = values.get("sweep") if isinstance(values, dict) else None
    gain = sweep.get("gain") if isinstance(sweep, dict) else None
    unique_gain = (
        isinstance(sweep, dict)
        and isinstance(gain, dict)
        and bool(gain)
        and all(sweep.get(key) is None for key in ("freq", "length"))
    )
    if doc.get("cfg_type") == "LegacyLabberCfg" and unique_gain:
        report.target_tag = _SPEC.tag

    report.cfg_status = "invalid"
    cfg = TypeAdapter(CfgSnapshot).validate_python(doc)
    validate_cfg_snapshot(cfg)
    if (
        cfg.cfg_type != "LegacyLabberCfg"
        or cfg.schema_version.split(".")[0].lstrip("0") != "1"
    ):
        report.target_tag = None
        report.cfg_status = "unsupported"
        raise ValueError("/docs/cfg: only LegacyLabberCfg 1.x is supported")
    if not unique_gain:
        report.cfg_status = "unresolved"
        raise ValueError("/docs/cfg: expected unique historical sweep.gain evidence")


def _plan(report: _Report, output_dir: Path) -> Container:
    """Read recognition layers in order and validate against the real gain Load."""
    metadata = RunMetadataContent(read_doc(report.source, "metadata"))
    report.experiment = metadata.experiment
    if report.experiment != _LEGACY_TAG:
        raise ValueError(f"not the historical {_LEGACY_TAG} experiment")
    report.data_status = "unsupported"
    _check_layout(report.source)
    report.data_status = "recognized"
    stored = _load_source(report)
    output = _transpose(stored)
    report.values_checked = True
    _require_legacy_gain(stored, report)
    doc = {**stored.docs["metadata"], "experiment": _SPEC.tag}
    output = replace(output, docs={**stored.docs, "metadata": doc})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CfgUnavailableWarning)
        restored = restore_run(output, spec=_SPEC)
    report.cfg_status = "unavailable"
    report.cfg_issue = restored.cfg_issue
    current_metadata = RunMetadataContent(restored.record.metadata)
    # load_run also projects the complete historical snapshot.
    _ = current_metadata.snapshot
    report.destination = output_dir / current_metadata.run_id / "data.h5"
    report.status = "ready"
    return output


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
            row.status = "conflict"
            row.reason = str(error)
            conflict = True
    return conflict


def _publish(plans: Sequence[tuple[_Report, Container]]) -> bool:
    """Publish a preflighted batch without replacing existing files; stop on error."""
    for row, output in plans:
        destination = row.destination
        if destination is None:
            raise ValueError("publication requires a planned destination")
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            save(destination, output)  # ADR-0063: never replace an existing file.
        except (OSError, ValueError) as error:
            row.status = "write_failed"
            row.reason = str(error)
            return False
        row.status = "converted"
    return True


def main(argv: Sequence[str] | None = None) -> int:
    """Plan explicit source paths from argv (or sys.argv) and print JSON rows.

    --output-dir selects an output tree; --write publishes ready files there.
    Without --write nothing is created. Conflicts block all writes; an error
    during publication stops later writes without rolling back converted files.
    Existing files and ledgers are not changed. Return 2 for conflicts or write
    errors, 1 if any source is pending, and 0 otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("sources", nargs="+", type=Path)
    args = parser.parse_args(argv)
    output_dir = args.output_dir.resolve()
    reports: list[_Report] = []
    plans: list[tuple[_Report, Container]] = []
    for source in args.sources:
        report = _Report(source=source)
        reports.append(report)
        try:
            output = _plan(report, output_dir)
        except (KeyError, OSError, ValueError) as error:
            report.reason = str(error)
        else:
            plans.append((report, output))
    if _batch_has_conflicts(reports) or (args.write and not _publish(plans)):
        code = 2
    else:
        code = int(any(report.status == "pending" for report in reports))
    print(TypeAdapter(list[_Report]).dump_json(reports, indent=2).decode())
    return code


if __name__ == "__main__":
    raise SystemExit(main())
