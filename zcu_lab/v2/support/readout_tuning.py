"""Shared sequence, acquisition sums and figures for the readout tuning axes."""

from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.ticker import ScalarFormatter
from numpy.typing import NDArray
from zcu_tools.analysis.readout_tuning import (
    ReadoutTuningAnalysis,
    analyze_readout_tuning,
    readout_tuning_sums,
    score_readout_tuning,
)
from zcu_tools.experiment.v2.runtime.schedule import SignalBuffer
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.shot_processing import AdditiveShotReducer, ShotIQ
from zcu_tools.program.v2 import Pulse, PulseReadout, TimelineBuilder

SUM_COUNT = 56
# After the pooled IQ sums: three round scores, their squares, and a valid count.
_ACQUISITION_COLUMNS = SUM_COUNT + 7


@dataclass(frozen=True)
class TuningAxis:
    """Readout axis presentation; see each experiment for the values it sweeps.

    title names the sweep in the figure title; name names the quantity in
    axis labels and legend entries. unit is the displayed unit. logarithmic
    selects log coordinates. pick_digits is the precision of the pick legend.
    """

    title: str
    name: str
    unit: str
    logarithmic: bool
    pick_digits: int = 5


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


def emit_tuning_block(
    builder: TimelineBuilder, x_pulse: Pulse.Cfg, readout: PulseReadout
) -> None:
    """Append X then five timeline-separated reads; retain the readout's delays.

    The caller sets reps, any sweep, and zero inter-block relax delay on builder.
    Builder compilation propagates illegal module settings and timing errors.
    """
    builder.emit(Pulse("qub_pulse", x_pulse))
    for _ in range(5):
        builder.emit(readout)
        builder.delay_by_timeline()
        builder.delay_auto()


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

    return AdditiveShotReducer(round_sums, (_ACQUISITION_COLUMNS,))


def tuning_live_buffer(
    plots: Plots, axis: TuningAxis, values: NDArray[np.float64], current: float
) -> SignalBuffer:
    """Open the two-panel live plot and return the acquisition buffer.

    Supply one coordinate per cell in axis.unit and the original point value
    in the same unit. Write tuning_reducer output into the buffer: the first
    56 columns are pooled IQ sums, the rest stay live-only.
    """
    fig, _ = plots.subplots(2, 1, num="measurement", sharex=True, figsize=(12, 9))
    top, bottom = fig.axes

    @plots.on_plot_thread
    def update(data: NDArray[np.float64]) -> tuple[Artist, ...]:
        _draw_tuning(
            (top, bottom),
            axis,
            values,
            data[:, :SUM_COUNT],
            current,
            sem=_round_sem(data),
        )
        return (fig,)

    buffer = SignalBuffer(
        (len(values), _ACQUISITION_COLUMNS), dtype=np.float64, on_update=update
    )
    update(buffer.array)
    fig.show()
    return buffer


def analyze_tuning(
    plots: Plots,
    axis: TuningAxis,
    values: NDArray[np.float64],
    sums: NDArray[np.float64],
    current: float | None,
) -> TuningPick:
    """Draw the two fit panels without bars and select from the pooled IQ sums.

    values has one coordinate per (56-column) cell in sums. Both it and the
    optional current-point marker use axis.unit. Unusable cells cannot win;
    if none is usable, both pick fields are None.
    """
    fig, _ = plots.subplots(2, 1, num="fit", sharex=True, figsize=(12, 9))
    top, bottom = fig.axes
    analysis = _draw_tuning((top, bottom), axis, values, sums, current)
    fig.show()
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


def _round_sem(data: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return sample SEM for r², λ and R at each cell; fewer than two rounds give NaN."""
    totals, squares = np.split(data[:, SUM_COUNT:-1], 2, axis=1)
    count = data[:, -1:]
    means = np.divide(totals, count, out=np.zeros_like(totals), where=count > 0)
    centered_squares = np.maximum(squares - totals * means, 0.0)
    variance = np.divide(
        centered_squares,
        count * (count - 1),
        out=np.full_like(totals, np.nan),
        where=count > 1,
    )
    return np.sqrt(variance)


def _draw_tuning(
    panels: tuple[Axes, Axes],
    axis: TuningAxis,
    values: NDArray[np.float64],
    sums: NDArray[np.float64],
    current: float | None,
    *,
    sem: NDArray[np.float64] | None = None,
) -> ReadoutTuningAnalysis:
    """Recompute the selection and render both panels, with round SEM only when supplied."""
    top, bottom = panels
    analysis = analyze_readout_tuning(sums)
    # Axes.clear resets limits to [0, 1]. Reset both shared axes before restoring log.
    bottom.set_xscale("linear")
    for ax in panels:
        ax.clear()
    if axis.logarithmic:
        bottom.set_xscale("log")
        bottom.xaxis.set_minor_formatter(ScalarFormatter())
    else:
        bottom.ticklabel_format(axis="x", style="plain", useOffset=False)
    for ax in panels:
        ax.grid(visible=True, which="both", alpha=0.2)
        if current is not None and (not axis.logarithmic or current > 0):
            ax.axvline(
                current, color="0.55", linestyle=":", label=f"Current {axis.name}"
            )

    stage = "Analyze" if sem is None else "Live"
    top.set(
        title=f"Readout tuning · {axis.title} sweep · {stage}",
        ylabel="Repeatability of consecutive reads, r²",
    )
    top.tick_params(labelbottom=False)
    bottom.set(xlabel=f"Readout {axis.name} ({axis.unit})", ylabel="λ or R (r = λ·R)")

    scores = analysis.scores
    measured = sums[:, 0] > 0
    r2_err, retention_err, reliability_err = (
        (None, None, None) if sem is None else sem.T
    )
    smoothed = np.exp(np.where(scores.valid, analysis.smoothed_log_r2, np.nan))
    top.plot(values, smoothed, color="C1", label="Smoothed (used for the pick)")
    if (pick := analysis.selected_index) is not None:
        value = f"{values[pick]:.{axis.pick_digits}g}"
        label = f"Pick: {axis.name} {value} {axis.unit}, r² {scores.r2[pick]:.4g}"
        if sem is not None and np.isfinite(sem[pick, 0]):
            label += f" ± {sem[pick, 0]:.3g}"
        top.axvline(values[pick], color="C3", linestyle="--", label=label)
    _draw_points(
        top,
        values,
        np.where(measured, scores.r2, np.nan),
        _Points("Measured", "o", "C0"),
        r2_err,
    )

    _draw_points(
        bottom,
        values,
        scores.lambda_,
        _Points("State kept between reads, λ (QND)", "s", "C2"),
        retention_err,
    )
    _draw_points(
        bottom,
        values,
        scores.reliability,
        _Points("Single-read reliability, R (SNR)", "^", "C4"),
        reliability_err,
    )
    low, high = bottom.get_ylim()
    bottom.set_ylim(min(0.0, low), max(1.0, high))
    top.legend(loc="best")
    bottom.legend(loc="best")
    return analysis


@dataclass(frozen=True)
class _Points:
    """Visible marker and identity for one IQ-derived quantity."""

    label: str
    marker: str
    color: str


def _draw_points(
    ax: Axes,
    coordinates: NDArray[np.float64],
    values: NDArray[np.float64],
    style: _Points,
    error: NDArray[np.float64] | None,
) -> None:
    """Plot unconnected points, adding capped bars only where error is finite."""
    if error is None:
        ax.plot(
            coordinates,
            values,
            style.marker,
            color=style.color,
            label=style.label,
            markersize=4,
        )
    else:
        ax.errorbar(
            coordinates,
            values,
            yerr=error,
            fmt=style.marker,
            linestyle="none",
            color=style.color,
            label=style.label,
            capsize=3,
            markersize=4,
        )
