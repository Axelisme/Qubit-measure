"""Phase analysis and figures shared by both Local Z experiments."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from textwrap import fill
from typing import Annotated

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from numpy.typing import NDArray
from zcu_tools.analysis.fitting import FitQuality, compute_fit_quality
from zcu_tools.analysis.fitting.phase_line import fit_phase_line
from zcu_tools.cfg_model import FieldMeta
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import CZGate, Pulse

from zcu_lab.v2.support import live_errorbar
from zcu_lab.v2.support.paired_ramsey import phase_near, phase_variance

from ._value_text import with_error

_FIGURE_SIZE = (12, 9)
_CAP_SIZE = 3
_QUBIT_STYLES = (("Qubit1", "C0", "o"), ("Qubit2", "C1", "s"))


@dataclass(frozen=True)
class LocalZOptions:
    """How to turn counts into phases.

    readout_correction acts when both qubits have a 3×3 matrix.
    """

    readout_correction: Annotated[bool, FieldMeta(label="Readout correction")] = True


@dataclass(frozen=True)
class LocalZFit:
    """One qubit's own phase per CZ, with the other qubit in g.

    slope_deg is that phase in degrees and correction_deg its negative; full turns
    cannot be told apart. slope_error_deg is the standard error of both from shot
    noise. The fitted line is intercept_deg + slope_deg × number of CZs, and
    fit_quality compares it with the plotted points. Without a fit, reason says why
    and the other fields are None.
    """

    intercept_deg: float | None = None
    slope_deg: float | None = None
    correction_deg: float | None = None
    slope_error_deg: float | None = None
    fit_quality: FitQuality | None = None
    reason: str | None = None


@dataclass(frozen=True)
class LocalZAnalysis:
    """The fits of Qubit1, then Qubit2."""

    fits: tuple[LocalZFit, LocalZFit]


@dataclass(frozen=True)
class QubitProjections:
    """Each target's P(e) − P(g), as if it had started in g with the other qubit in g.

    Both arrays are (2, 2, N): target Qubit1/Qubit2, projection X/Y, number of CZs.
    variances are shot variances; X and Y come from different shots. Unmeasured
    points are NaN.
    """

    values: NDArray[np.float64]
    variances: NDArray[np.float64]


def validate_sequence(
    gate: CZGate.Cfg,
    qubit1: Sequence[Pulse.Cfg],
    qubit2: Sequence[Pulse.Cfg],
    gate_counts: list[int],
) -> None:
    """Raise ValueError for settings that Local Z cannot use.

    qubit1 and qubit2 are the calibrated pulses each qubit plays. They must share
    that qubit's CZ generator and have a number as phase. The numbers of CZs must
    increase in steps of one.
    """
    for drive, pulses in ((gate.pulse_qubit1, qubit1), (gate.pulse_qubit2, qubit2)):
        for pulse in pulses:
            if pulse.ch != drive.ch:
                raise ValueError("CZ, Xπ and Xπ/2 must use the same qubit generator")
            if not isinstance(pulse.phase, (int, float)) or not np.isfinite(
                pulse.phase
            ):
                raise ValueError("Xπ and Xπ/2 phases must be finite numbers")
    if any(b - a != 1 for a, b in pairwise(gate_counts)):
        raise ValueError("Gate counts must increase in steps of one")


def start_live_view(
    plots: Plots, title: str, gate_counts: NDArray[np.int64]
) -> Callable[[QubitProjections], None]:
    """Show the empty Run figure and return the function that redraws its two curves.

    Each qubit gets one curve of accumulated phase with shot SEM. No fit is made. The
    returned function may be called from any thread.
    """
    fig, ax = plots.subplots(num="local_z", figsize=_FIGURE_SIZE, layout="constrained")
    fig.suptitle(title, fontsize=15)
    _format_axes(ax, gate_counts)
    curves = [
        live_errorbar(ax, label=qubit, capsize=_CAP_SIZE, marker=marker)
        for qubit, _, marker in _QUBIT_STYLES
    ]
    ax.legend(loc="upper left")
    fig.show()

    @plots.on_plot_thread
    def draw(points: QubitProjections) -> tuple[Artist, ...]:
        return tuple(
            artist
            for curve, values, variances in zip(
                curves, points.values, points.variances, strict=True
            )
            for artist in curve.set(
                gate_counts.astype(np.float64),
                *_accumulated_phase(gate_counts, values, variances),
            )
        )

    return draw


def analyze_phases(
    plots: Plots,
    title: str,
    gate_counts: NDArray[np.int64],
    points: QubitProjections,
    groups: Sequence[QubitProjections],
) -> LocalZAnalysis:
    """Fit each qubit's phase per CZ and draw the Analyze figure.

    points are what the Run figure shows. groups are independent sets of shots, each
    with its own contrast and starting phase, that share one phase per CZ for each
    qubit. A qubit without a fit keeps its points and gives the reason; the other one
    is not affected.
    """
    fig, ax = plots.subplots(num="local_z", figsize=_FIGURE_SIZE, layout="constrained")
    _format_axes(ax, gate_counts)
    dense = np.linspace(gate_counts[0], gate_counts[-1], 201)
    fits: list[LocalZFit] = []
    for qubit, (name, color, marker) in enumerate(_QUBIT_STYLES):
        phase, sem = _accumulated_phase(
            gate_counts, points.values[qubit], points.variances[qubit]
        )
        fit = _fit_qubit(
            gate_counts,
            points.values[qubit],
            points.variances[qubit],
            [(group.values[qubit], group.variances[qubit]) for group in groups],
        )
        fits.append(fit)
        ax.errorbar(
            gate_counts,
            phase,
            yerr=sem,
            fmt=f"{marker}-" if fit.slope_deg is None else marker,
            color=color,
            capsize=_CAP_SIZE,
            label=f"{name} ± shot SEM",
        )
        if fit.slope_deg is not None and fit.intercept_deg is not None:
            ax.plot(
                dense,
                fit.intercept_deg + fit.slope_deg * dense,
                "-",
                color=color,
                label=f"{name} linear fit",
            )
    fig.suptitle(f"{title}\n{_headline(fits)}", fontsize=15)
    fig.legend(loc="outside lower center", ncols=4)
    return LocalZAnalysis((fits[0], fits[1]))


def _format_axes(ax: Axes, gate_counts: NDArray[np.int64]) -> None:
    ax.set(
        xlabel="Number of CZ gates",
        ylabel="Accumulated phase (deg)",
        xticks=gate_counts,
        xlim=(gate_counts[0] - 0.2, gate_counts[-1] + 0.2),
    )


def _trial_slope(gate_counts: NDArray[np.int64], values: NDArray[np.float64]) -> float:
    """Return the phase per CZ that best lines up one qubit's (X/Y, N) points.

    Turning point n back by n × this many degrees leaves them all in nearly one
    direction, which fixes the full turns between points. Unwrapping neighbour by
    neighbour would lose a turn when noise pushes a step near 180° past it. Without
    two measured neighbours the turns are unknown and the result is 0.
    """
    measured = np.flatnonzero(np.isfinite(values).all(axis=0))
    if len(measured) < 2 or np.diff(measured).min() > 1:
        return 0.0
    vectors = values[0, measured] + 1j * values[1, measured]
    slopes = np.arange(-180, 180, 0.5)
    turned = np.exp(-1j * np.radians(np.outer(slopes, gate_counts[measured])))
    return float(slopes[np.argmax(np.abs(turned @ vectors))])


def _accumulated_phase(
    gate_counts: NDArray[np.int64],
    values: NDArray[np.float64],
    variances: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return one qubit's phase after each number of CZs and its shot SEM, in degrees.

    values and variances are (X/Y, N). Full turns are counted along the trial slope.
    """
    trial = _trial_slope(gate_counts, values)
    vectors = (values[0] + 1j * values[1]) * np.exp(
        -1j * np.radians(trial * gate_counts)
    )
    start = float(np.degrees(np.angle(np.nansum(vectors))))
    phase = trial * gate_counts + phase_near(np.degrees(np.angle(vectors)), start)
    return phase, np.sqrt(phase_variance(*values, *variances))


def _fit_qubit(
    gate_counts: NDArray[np.int64],
    values: NDArray[np.float64],
    variances: NDArray[np.float64],
    groups: Sequence[tuple[NDArray[np.float64], NDArray[np.float64]]],
) -> LocalZFit:
    """Fit one phase per CZ to every group, and the line through the plotted points.

    values and variances are the qubit's plotted (X/Y, N) points; groups holds the
    same pair for each independent set of shots.
    """
    # 1. Give each group its own line. The trial slope is taken out first, so the
    #    steps left are small and none can be mistaken for one a full turn away.
    trial = _trial_slope(gate_counts, values)
    slopes, errors = [], []
    for x_y, noise in groups:
        phase_noise = phase_variance(*x_y, *noise)
        measured = np.flatnonzero(np.isfinite(phase_noise))
        if len(measured) < 3 or np.diff(measured).min() > 1:
            return LocalZFit(
                reason="the fit needs a phase at three or more numbers of CZs, "
                "two of them neighbours"
                + (", from every starting state" if len(groups) > 1 else "")
            )
        left = np.degrees(np.arctan2(x_y[1], x_y[0])) - trial * gate_counts
        line = fit_phase_line(
            gate_counts[measured].astype(np.float64),
            left[measured],
            phase_noise[measured],
        )
        if line.slope_deg is None or line.slope_error_deg is None:
            return LocalZFit(reason=line.reason)
        slopes.append(line.slope_deg)
        errors.append(line.slope_error_deg)

    # 2. The weighted mean of those slopes is the joint fit of one shared slope.
    weights = np.array(errors) ** -2.0
    slope = trial + float(np.average(slopes, weights=weights))
    error = float(weights.sum() ** -0.5)

    # 3. Put the line with that slope through the plotted points.
    phase, sem = _accumulated_phase(gate_counts, values, variances)
    shown = np.isfinite(sem) & (sem > 0)
    n = gate_counts[shown].astype(np.float64)
    phase, sem = phase[shown], sem[shown]
    intercept = float(np.average(phase - slope * n, weights=sem**-2.0))
    quality = compute_fit_quality(
        phase, intercept + slope * n, {"slope_deg": slope}, np.array([[error**2]])
    )
    return LocalZFit(intercept, slope, -slope, error, quality)


def _headline(fits: Sequence[LocalZFit]) -> str:
    """Give both corrections with their standard errors, or why one is missing."""
    texts = [
        f"{name}: no correction, {fit.reason}"
        if fit.correction_deg is None or fit.slope_error_deg is None
        else f"{name} correction = {with_error(fit.correction_deg, fit.slope_error_deg, signed=True)} deg"
        for (name, _, _), fit in zip(_QUBIT_STYLES, fits, strict=True)
    ]
    if any(fit.correction_deg is None for fit in fits):
        return "\n".join(fill(text, width=105) for text in texts)
    return " · ".join(texts)
