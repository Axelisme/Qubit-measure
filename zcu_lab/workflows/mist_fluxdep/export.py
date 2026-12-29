"""Independent MIST run conversion to Labber, not samples."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from zcu_tools.datafile import (
    ContainerAttrs,
    ContainerV4,
    DataArray,
    LabberMetadata,
    LabberPayload,
    validate_data_arrays,
)
from zcu_tools.experiment.metadata import CfgSnapshot
from zcu_tools.experiment.native_persistence import PreparedRunData
from zcu_tools.experiment.workflows.export import (
    FluxdepExportOutput,
    load_trace,
    write_outputs,
)
from zcu_tools.experiment.workflows.saved_run import (
    SavedRecord,
    read_manifest,
    read_records,
)

from zcu_lab.v2.mist.power_dep.single_trace.core import PowerDepExp
from zcu_lab.workflows.mist_fluxdep.workflow import MISTPlan, MISTPoint


@dataclass(frozen=True)
class MISTExportReport:
    """Report raw MIST export results so callers can identify missing science inputs.

    outputs lists the selected Labber writer result, including path,
    status and failure reason. missing_records remains an empty tuple because
    saved_run only returns committed records, without reconstructing missing ones.
    """

    outputs: tuple[FluxdepExportOutput, ...]
    missing_records: tuple[Path, ...]


def _validate_gain_grid(
    traces: dict[int, LabberPayload], index: int, trace: LabberPayload
) -> None:
    """Require this trace to match the first earlier acquisition, when present."""
    if not traces:
        return
    first_index, first_trace = next(iter(traces.items()))
    if not np.array_equal(trace.axes[0].values, first_trace.axes[0].values):
        raise ValueError(
            f"MIST actual gain grids differ: point {first_index} "
            f"{first_trace.axes[0].values.tolist()} versus "
            f"point {index} {trace.axes[0].values.tolist()}"
        )


def _collect_mist_traces(
    plan: MISTPlan,
    points: tuple[SavedRecord[MISTPoint], ...],
    mode: Literal["excited", "ground"],
) -> tuple[NDArray[np.float64], NDArray[np.float64], dict[int, LabberPayload]]:
    """Load selected traces, preserving source-path errors and missing-row NaNs."""
    fluxes = np.array(plan.fluxes)
    success = np.full(len(fluxes), np.nan)
    seen: set[int] = set()
    traces: dict[int, LabberPayload] = {}
    for saved in points:
        point = saved.record
        try:
            if (
                point.index < 0
                or point.index >= len(fluxes)
                or point.index in seen
                or not np.isfinite(point.flux)
            ):
                raise ValueError(
                    "MIST index must be unique/inside plan and flux finite"
                )
            seen.add(point.index)
            selected = point.traces.get(mode)
            gain_file = selected.gain_file if selected is not None else point.gain_file
            completed = selected.success if selected is not None else point.success
            if point.traces and selected is None:
                continue
            if completed and gain_file is None:
                raise ValueError("MIST success must identify its Completed acquisition")
            fluxes[point.index] = point.flux
            if gain_file is None:
                continue
            trace = load_trace(
                saved.directory,
                gain_file,
                PowerDepExp.RUN_SPEC,
                allow_stopped=True,
            )
            _validate_gain_grid(traces, point.index, trace)
            traces[point.index] = trace
            if completed:
                success[point.index] = 1.0
        except ValueError as error:
            raise ValueError(f"{saved.record_path}: {error}") from error
    if not traces:
        raise ValueError("No usable committed MIST acquisition")
    return fluxes, success, traces


def prepare_export(
    plan: MISTPlan,
    points: tuple[SavedRecord[MISTPoint], ...],
    *,
    mode: Literal["excited", "ground"] | None = None,
) -> PreparedRunData:
    """Assemble raw MIST response across flux and gain for offline analysis.

    Stopped partial traces retain their native reference with success=False.
    They export raw IQ, including NaN, without contributing an acquisition-success
    value. Complete and stopped native acquisitions are accepted; other completion
    states reject.

    Return Flux × Gain Signal and Flux-only Success (1 or NaN). The gain
    axis comes from saved acquisitions, not the requested plan. All acquired
    points must have exactly the same actual gain grid; mismatches raise a
    source-named error listing both point indexes and their gain values.
    mode selects a preparation; None selects ground for a ground-only plan and
    excited otherwise. Historical single-trace records retain their native file.

    plan is the fixed manifest plan; points are structured saved commits. Only
    named final mist/gain files enter the payload. Missing rows retain NaN.
    The historical "Readout Gain" label denotes the measured disturbance gain.
    No usable trace, bad index/reference or schema mismatch raises
    before outputs are allocated; the source record/native path is diagnosed.
    """
    mode = (
        ("ground" if plan.measure_mode == "ground" else "excited")
        if mode is None
        else mode
    )
    if plan.measure_mode != "both" and mode != plan.measure_mode:
        raise ValueError(f"Preparation {mode!r} was not requested by the MIST plan")
    fluxes, success, traces = _collect_mist_traces(plan, points, mode)
    gains = next(iter(traces.values())).axes[0].values
    signal = np.full((len(fluxes), len(gains)), complex(np.nan, np.nan))
    for index, trace in traces.items():
        signal[index] = trace.z
    arrays = {
        "Flux": DataArray(fluxes, unit=plan.flux_unit),
        "Readout Gain": DataArray(gains, unit="a.u."),
        "signal": DataArray(signal, dims=("Flux", "Readout Gain"), unit="a.u."),
        "success": DataArray(success, dims=("Flux",)),
    }
    validate_data_arrays(arrays)
    return PreparedRunData(
        ContainerV4(
            vars=arrays,
            docs={},
            groups={},
            attrs=ContainerAttrs("4.0", "zcu_lab", "workflow-export", {}),
        ),
        CfgSnapshot(
            values=plan.model_dump(mode="json"),
            cfg_type="MISTPlan",
            schema_version="1.0",
        ),
        LabberMetadata(
            comment=f"Committed MIST {mode} raw gain traces and acquisition success"
        ),
        experiment_tag="mist_fluxdep",
        labber_layout="independent",
    )


def export_run(
    run: Path,
    *,
    database: Path | None = None,
    mode: Literal["excited", "ground"] | None = None,
) -> MISTExportReport:
    """Export raw MIST response across flux and gain for offline analysis.

    run is the metadata directory. Providing database writes Labber; omitting
    it raises before any write. Samples is not supported. mode selects
    excited/ground; None selects ground for a ground-only plan and excited
    otherwise. Exporting both modes requires separate calls, each writing a new
    Labber file.
    Fixed manifest and each record.json provide input, not journal or leftover
    files. Missing records are not reconstructed or listed; malformed inputs
    name their source.
    Prepare errors allocate nothing; writers return independent typed failures.
    """
    if database is None:
        raise ValueError("Provide --database for Labber")
    manifest = read_manifest(run, "mist_fluxdep")
    try:
        plan = MISTPlan.model_validate(manifest.plan)
        if plan.snapshot.entry_name != manifest.identity.entry_name:
            raise ValueError("Plan snapshot entry and manifest identity differ")
    except ValueError as error:
        raise ValueError(f"{run}/manifest.json: {error}") from error
    points = read_records(run, MISTPoint)
    prepared = prepare_export(plan, points, mode=mode)
    outputs_written = write_outputs(
        manifest,
        prepared,
        plan.snapshot,
        database=database,
    )
    return MISTExportReport(outputs_written, ())


def main(argv: list[str] | None = None) -> int:
    """Export saved MIST flux/gain data for offline analysis from CLI arguments.

    Return 1 on an isolated writer failure and 0 when all writers succeed.

    argv omits the executable. --database writes Labber and is required.
    Malformed inputs raise; writer results are printed.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--database", type=Path)
    parser.add_argument("--mode", choices=("excited", "ground"))
    args = parser.parse_args(argv)
    if args.database is None:
        parser.error("Provide --database for Labber")
    report = export_run(args.run, database=args.database, mode=args.mode)
    for source in report.missing_records:
        print(f"Missing record: {source}")
    for out in report.outputs:
        print(f"{out.format}: {out.status}: {out.path}: {out.error or ''}")
    return int(any(out.status == "failed" for out in report.outputs))


if __name__ == "__main__":
    raise SystemExit(main())
