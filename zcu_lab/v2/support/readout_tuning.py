"""Shared acquisition sums, summaries and bound notes for readout tuning."""

from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray
from zcu_tools.analysis.readout_normalization import ReadoutNormalizer
from zcu_tools.analysis.readout_tuning import (
    ReadoutTuningAnalysis,
    readout_tuning_sums,
)
from zcu_tools.program.shot_processing import AdditiveShotReducer, ShotIQ
from zcu_tools.program.v2 import PulseReadout, SweepCfg

SUM_COUNT = 56
_REFERENCE_BLOCKS = 4


type ReadoutAxis = Literal["Frequency", "Gain", "Length"]


def format_bound_note(axis: ReadoutAxis, bound: Literal["upper", "lower"]) -> str:
    """Label the selected bound of a readout tuning axis; the caller decides which end."""
    return f"{axis} at {bound} bound"


def sweep_bound_note(
    axis: ReadoutAxis,
    value: float,
    sweep: NDArray[np.float64],
) -> str | None:
    """Label a picked measured endpoint, or return None inside the sweep.

    Pass the one-dimensional measured coordinates in either monotonic order
    and the selected coordinate in the same units (MHz, a.u., or µs). A
    one-point sweep has no bound note. Upper and lower follow numeric order,
    except Gain uses magnitude order unless the sweep crosses zero.
    """
    if len(sweep) < 2:
        return None
    lower, upper = sorted((sweep[0], sweep[-1]))
    if axis == "Gain" and upper <= 0:
        lower, upper = upper, lower
    if value == upper:
        return format_bound_note(axis, "upper")
    if value == lower:
        return format_bound_note(axis, "lower")
    return None


@dataclass(frozen=True)
class TuningSelection:
    """Describe a tuning sweep without returning the per-cell curve.

    index is the zero-based cell in scan order, or None if no cell is usable.
    valid_cells counts scores eligible for selection; total_cells counts
    all grid cells, including unmeasured cells.
    position is first, last, or interior in scan order, or None without a pick.
    """

    index: int | None
    valid_cells: int
    total_cells: int
    position: Literal["first", "last", "interior"] | None


class TuningPick(NamedTuple):
    """Return the selected value, unsmoothed r², and sweep coverage.

    value uses the displayed axis unit. value and r2 are None without a pick.
    """

    value: float | None
    r2: float | None
    selection: TuningSelection


def require_tuning_waveform(readout: PulseReadout.Cfg) -> PulseReadout.Cfg:
    """Return the readout cfg unchanged; reject waveforms other than const or flat_top."""
    if readout.waveform.style not in {"const", "flat_top"}:
        raise ValueError("Readout tuning only supports const and flat_top waveforms.")
    return readout


def require_tuning_gain_sweep(sweep: SweepCfg) -> SweepCfg:
    """Return the gain sweep unchanged or raise ValueError for invalid endpoints.

    Start and stop are in a.u. Both must be nonzero, have the same sign,
    and have magnitude at most 1.
    """
    if not (0 < abs(sweep.start) <= 1 and 0 < abs(sweep.stop) <= 1):
        raise ValueError(
            "Gain sweep endpoints must be nonzero with magnitude at most 1."
        )
    if (sweep.start < 0) != (sweep.stop < 0):
        raise ValueError("Gain sweep endpoints must have the same sign.")
    return sweep


def require_nonzero_readout_gain(readout: PulseReadout.Cfg) -> PulseReadout.Cfg:
    """Return the readout cfg unchanged; reject zero gain, which gives no signal."""
    if readout.gain == 0.0:
        raise ValueError("The readout module's gain must be nonzero.")
    return readout


def resized_pulse_length(readout: PulseReadout.Cfg, window: float) -> float:
    """Return the pulse length in µs for window, keeping the cfg's length margin.

    The caller supplies the new ADC window in µs. Cfg timing must be scalar;
    float conversion or an unavailable asset duration raises.
    """
    return float(readout.waveform.length) + (window - float(readout.ro_length))


def tuning_reducer(adc: int) -> AdditiveShotReducer:
    """Return one measurement's reducer for the 56 normalized IQ sums on adc.

    Reuse the reducer for all rounds and cells of the measurement, even if
    cells acquire separately. On the first round use at most the first four
    five-read blocks of the first cell, or all its blocks if fewer. Subtract
    their mean IQ and divide by their scalar RMS distance to that mean for
    all reads. A missing ADC, masked shots, or a zero or nonfinite scale raises.
    """
    normalize = ReadoutNormalizer(reference_reps=_REFERENCE_BLOCKS)

    def round_sums(shots: ShotIQ, mask: NDArray[np.bool_]) -> NDArray[np.float64]:
        if not mask.all():
            raise ValueError("Readout tuning requires unmasked five-read blocks")
        return readout_tuning_sums(normalize(shots[adc]))

    return AdditiveShotReducer(round_sums, (SUM_COUNT,))


def tuning_pick(
    analysis: ReadoutTuningAnalysis, values: NDArray[np.float64]
) -> TuningPick:
    """Summarize a scored sweep without retaining curves.

    Pass one coordinate per cell in analysis, in the displayed axis unit.
    If no cell was selected, the picked value and score are both None.
    """
    index = analysis.selected_index
    position: Literal["first", "last", "interior"] | None = None
    if index == 0:
        position = "first"
    elif index == len(values) - 1:
        position = "last"
    elif index is not None:
        position = "interior"
    selection = TuningSelection(
        index=index,
        valid_cells=int(np.count_nonzero(analysis.scores.valid)),
        total_cells=len(values),
        position=position,
    )
    if index is None:
        return TuningPick(None, None, selection)
    return TuningPick(float(values[index]), float(analysis.scores.r2[index]), selection)
