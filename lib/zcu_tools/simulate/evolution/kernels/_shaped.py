"""Model-only bounds shared by shaped propagation guards."""

import numpy as np
from numpy.typing import NDArray

from ..kernel import SegmentTable
from ..secular import ModelSource
from ..workplan import WorkPlan
from ._workload_facts import DriveBound, drive_bound, envelope_bounds


def drive_bounds(
    table: SegmentTable,
    rows: NDArray[np.int64],
    source: ModelSource,
    work_plan: WorkPlan,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return drive norms, legacy secular rates and transfer split terms per row.

    Multiply the transfer term by duration and step squared. The term is
    zero without transfer. Share model/port scalars without reading density.
    """
    bounds: dict[tuple[tuple[int, ...], bytes, int], DriveBound] = {}
    strengths, rates = np.empty(len(rows)), np.empty(len(rows))
    transfer = np.zeros(len(rows))
    peaks = envelope_bounds(table, work_plan).peaks
    for index, row in enumerate(rows):
        level = tuple(int(v) for v in table.level[row])
        port = int(table.tone_port[row, 0])
        key = level, table.shift(row), port
        if key not in bounds:
            model = table.model(source, row)
            bounds[key] = drive_bound(source, model, port, work_plan)
        bound = bounds[key]
        strengths[index], rates[index] = bound.strength, bound.secular.rate
        if bound.secular.transfer:
            gain = (
                abs(table.tone_amplitude[row, 0]) * peaks[table.tone_envelope[row, 0]]
            )
            transfer[index] = bound.transfer_defect(
                gain, table.tone_frequency_ghz[row, 0]
            )
    return strengths, rates, transfer
