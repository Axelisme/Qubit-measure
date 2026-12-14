"""Model-only bounds shared by shaped propagation guards."""

import numpy as np
from numpy.typing import NDArray

from ..kernel import SegmentTable
from ..secular import ModelSource
from ..workplan import WorkPlan
from ._workload_facts import DriveBound, drive_bound, envelope_bounds

SAMBE_SPLIT_LIMIT = 0.01


def row_drive_bounds(
    table: SegmentTable,
    rows: NDArray[np.int64],
    source: ModelSource,
    work_plan: WorkPlan,
) -> tuple[DriveBound, ...]:
    """Resolve model/port bounds in row order, sharing equal level/shift/port."""
    bounds: dict[tuple[tuple[int, ...], bytes, int], DriveBound] = {}
    aligned = []
    for row in rows:
        level = tuple(int(v) for v in table.level[row])
        port = int(table.tone_port[row, 0])
        key = level, table.shift(row), port
        if key not in bounds:
            model = table.model(source, row)
            bounds[key] = drive_bound(source, model, port, work_plan)
        aligned.append(bounds[key])
    return tuple(aligned)


def sambe_split(
    drive: DriveBound,
    peak_gain: float,
    frequency_ghz: float,
    duration_ns: float,
    step_ns: float,
) -> float:
    """Estimate whole-segment Strang split at the positive full step_ns."""
    legacy = drive.secular.rate * (peak_gain * drive.strength) ** 2
    transfer = drive.transfer_defect(peak_gain, frequency_ghz, step_ns=step_ns)
    return duration_ns * step_ns**2 * (legacy + transfer)


def drive_bounds(
    table: SegmentTable,
    rows: NDArray[np.int64],
    source: ModelSource,
    work_plan: WorkPlan,
    *,
    transfer_step_ns: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return drive norms, legacy secular rates and transfer split terms per row.

    Multiply the transfer term by duration and step squared. Pass positive
    transfer_step_ns aligned with rows to estimate at fixed steps; otherwise
    return step-independent coefficients. No transfer gives a zero term.
    """
    drives = row_drive_bounds(table, rows, source, work_plan)
    strengths, rates = np.empty(len(rows)), np.empty(len(rows))
    transfer = np.zeros(len(rows))
    peaks = envelope_bounds(table, work_plan).peaks
    for index, (row, bound) in enumerate(zip(rows, drives, strict=True)):
        strengths[index], rates[index] = bound.strength, bound.secular.rate
        if bound.secular.transfer:
            gain = (
                abs(table.tone_amplitude[row, 0]) * peaks[table.tone_envelope[row, 0]]
            )
            step = None if transfer_step_ns is None else float(transfer_step_ns[index])
            transfer[index] = bound.transfer_defect(
                gain, table.tone_frequency_ghz[row, 0], step_ns=step
            )
    return strengths, rates, transfer
