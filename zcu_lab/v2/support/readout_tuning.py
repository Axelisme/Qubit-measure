"""Shared acquisition sums, plot points and summaries for the readout tuning axes."""

from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
from matplotlib.axes import Axes
from matplotlib.container import ErrorbarContainer
from matplotlib.lines import Line2D
from numpy.typing import NDArray
from zcu_tools.analysis.readout_tuning import (
    ReadoutTuningAnalysis,
    readout_tuning_sums,
    score_readout_tuning,
)
from zcu_tools.analysis.round_uncertainty import round_sem
from zcu_tools.program.shot_processing import AdditiveShotReducer, ShotIQ
from zcu_tools.program.v2 import PulseReadout

SUM_COUNT = 56
# After the pooled IQ sums: three round scores, their squares, and a valid count.
TUNING_BUFFER_COLUMNS = SUM_COUNT + 7


@dataclass(frozen=True)
class TuningSelection:
    """Describe a tuning sweep without returning the per-cell curve.

    index is the zero-based cell in scan order, or None if no cell is usable.
    current is the Run's reference readout setting in the axis unit, or None
    if no configuration is available. valid_cells counts scores eligible for
    selection; total_cells counts all grid cells, including unmeasured cells.
    position is first, last, or interior in scan order, or None without a pick.
    """

    index: int | None
    current: float | None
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


def resized_pulse_length(readout: PulseReadout.Cfg, window: float) -> float:
    """Return the pulse length in µs for window, keeping the cfg's length margin.

    The caller supplies the new ADC window in µs. Cfg timing must be scalar;
    float conversion or an unavailable asset duration raises.
    """
    return float(readout.waveform.length) + (window - float(readout.ro_length))


def tuning_reducer(adc: int) -> AdditiveShotReducer:
    """Pool the 56 IQ sums and seven live-only round accumulators on ADC adc.

    Each round must contain all five reads per block with no masked shots.
    A missing ADC or masked shots raises rather than silently reducing the data.
    """

    def round_sums(shots: ShotIQ, mask: NDArray[np.bool_]) -> NDArray[np.float64]:
        if not mask.all():
            raise ValueError("Readout tuning requires unmasked five-read blocks")
        sums = readout_tuning_sums(shots[adc])
        scores = score_readout_tuning(sums)
        quantities = np.column_stack((scores.r2, scores.lambda_, scores.reliability))
        values = np.where(scores.valid[:, None], quantities, 0.0)
        return np.column_stack(
            (sums, values, values**2, scores.valid.astype(np.float64))
        )

    return AdditiveShotReducer(round_sums, (TUNING_BUFFER_COLUMNS,))


def tuning_pick(
    analysis: ReadoutTuningAnalysis, values: NDArray[np.float64], current: float | None
) -> TuningPick:
    """Summarize a scored sweep and its reference value without retaining curves.

    Pass one coordinate per cell in analysis, in the same unit as current.
    A missing reference is None. If no cell was selected, the picked value
    and score are both None.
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
        current=current,
        valid_cells=int(np.count_nonzero(analysis.scores.valid)),
        total_cells=len(values),
        position=position,
    )
    if index is None:
        return TuningPick(None, None, selection)
    return TuningPick(float(values[index]), float(analysis.scores.r2[index]), selection)


def tuning_round_sem(data: NDArray[np.float64]) -> NDArray[np.float64]:
    """Read the live-only columns of tuning_reducer output and return per-cell SEM.

    Columns of the result are r², λ, and R. A cell with fewer than two valid
    rounds (including an unmeasured cell) has NaN errors.
    """
    totals, squares = np.split(data[:, SUM_COUNT:-1], 2, axis=1)
    return round_sem(totals, squares, data[:, -1:])


def tuning_points(
    ax: Axes,
    coordinates: NDArray[np.float64],
    values: NDArray[np.float64],
    error: NDArray[np.float64] | None,
    *,
    marker: str,
    color: str,
) -> Line2D | ErrorbarContainer:
    """Add unconnected points to the supplied axes and return their legend handle.

    Pass matching one-dimensional coordinates and values, and matching
    nonnegative symmetric errors or None. NaN errors leave only the points.
    Use Matplotlib marker and color names. Invalid shapes or a negative error
    raise ValueError. The caller owns axis formatting, labels and presentation.
    """
    if error is None:
        return ax.plot(coordinates, values, marker, color=color, markersize=4)[0]
    return ax.errorbar(
        coordinates,
        values,
        yerr=error,
        fmt=marker,
        linestyle="none",
        color=color,
        capsize=3,
        markersize=4,
    )
