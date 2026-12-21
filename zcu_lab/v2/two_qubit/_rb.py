"""Return-probability figures and Analyze input shared by both paired RB experiments."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from textwrap import fill
from typing import Annotated

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from numpy.typing import NDArray
from zcu_tools.cfg_model import FieldMeta
from zcu_tools.plotting.plots import Plots

from zcu_lab.v2.support import live_errorbar
from zcu_lab.v2.support.paired_rb_analysis import RBEstimate

_FIGURE_SIZE = (12, 9)
_CAP_SIZE = 3
_ARM_STYLES = (("Reference", "C0", "o"), ("CZ interleaved", "C3", "s"))


@dataclass(frozen=True)
class RBAnalyzeInput:
    """What the operator chooses in Analyze; the bootstrap keeps its RBOptions defaults."""

    readout_correction: Annotated[bool, FieldMeta(label="Readout correction")] = True


@dataclass(frozen=True)
class SequenceReturns:
    """Return probability of every random sequence and its shot variance.

    Both arrays are (seed, arm, depth), with arm 0 the reference and arm 1 the one with
    added CZs. Unmeasured points are NaN.
    """

    values: NDArray[np.float64]
    variances: NDArray[np.float64]


@dataclass(frozen=True)
class ArmDecay:
    """One arm's fitted return: amplitude × p ** (number of random Cliffords) + offset."""

    amplitude: float
    p: float
    offset: float


def start_live_view(
    plots: Plots, title: str, return_label: str, depths: NDArray[np.int64]
) -> Callable[[SequenceReturns], None]:
    """Show the empty Run figure and return the function that redraws both arms.

    Each arm gets a pale dot per sequence and a connected mean with shot SEM. The line
    above the plot counts the sequences that each arm has measured so far.
    return_label names the plotted probability. No fit is made. The returned function
    may be called from any thread.
    """
    fig, ax = plots.subplots(num="return", figsize=_FIGURE_SIZE, layout="constrained")
    fig.suptitle(title, fontsize=15)
    _format_axes(ax, return_label)
    ax.set_prop_cycle(color=[to_hex(color) for _, color, _ in _ARM_STYLES])
    curves = [
        live_errorbar(ax, label=arm, capsize=_CAP_SIZE, marker=marker)
        for arm, _, marker in _ARM_STYLES
    ]
    empty = np.empty(0)
    dots = [_plot_dots(ax, empty, empty, color) for _, color, _ in _ARM_STYLES]
    ax.legend(loc="upper right")
    fig.show()

    @plots.on_plot_thread
    def draw(returns: SequenceReturns) -> tuple[Artist, ...]:
        means, sems = _mean_returns(returns)
        measured = np.isfinite(returns.values).any(axis=2).sum(axis=0)
        counts = " · ".join(
            f"{arm} {count}"
            for (arm, _, _), count in zip(_ARM_STYLES, measured, strict=True)
        )
        ax.set_title(f"Sequences measured, of {len(returns.values)}: {counts}")
        changed: list[Artist] = [ax.title]
        for arm, (curve, line) in enumerate(zip(curves, dots, strict=True)):
            line.set_data(*_dot_positions(depths, returns, arm))
            # Setting the curve rescales the axes to every line, dots included.
            changed += [line, *curve.set(depths.astype(float), means[arm], sems[arm])]
        return tuple(changed)

    return draw


def draw_analysis(
    plots: Plots,
    title: str,
    return_label: str,
    depths: NDArray[np.int64],
    returns: SequenceReturns,
    result: tuple[RBEstimate, tuple[ArmDecay, ArmDecay]] | str,
) -> None:
    """Draw the points of the Run figure with both fits and the CZ fidelity.

    result is the estimate with the decays of the reference and interleaved arm, or the
    reason why there is none. Without fits the mean points are connected as in Run.
    """
    fig, ax = plots.subplots(num="return", figsize=_FIGURE_SIZE, layout="constrained")
    _format_axes(ax, return_label)
    means, sems = _mean_returns(returns)
    for arm, (name, color, marker) in enumerate(_ARM_STYLES):
        _plot_dots(ax, *_dot_positions(depths, returns, arm), color)
        ax.errorbar(
            depths,
            means[arm],
            yerr=sems[arm],
            fmt=f"{marker}-" if isinstance(result, str) else marker,
            color=color,
            capsize=_CAP_SIZE,
            label=name,
        )
    if isinstance(result, str):
        headline = fill(f"No CZ fidelity: {result}", width=105)
    else:
        estimate, decays = result
        dense = np.linspace(depths[0], depths[-1], 401)
        for decay, (name, color, _) in zip(decays, _ARM_STYLES, strict=True):
            ax.plot(
                dense,
                decay.amplitude * decay.p**dense + decay.offset,
                "-",
                color=color,
                label=f"{name} fit",
            )
        headline = (
            f"CZ fidelity = {100 * (1 - estimate.gate_error):.2f}% · 95% CI "
            f"[{100 * (1 - estimate.error_ci_high):.2f}, "
            f"{100 * (1 - estimate.error_ci_low):.2f}]% · "
            f"{estimate.n_paired_seeds} sequences"
        )
    ax.legend(loc="upper right")
    fig.suptitle(f"{title}\n{headline}", fontsize=15)


def _format_axes(ax: Axes, return_label: str) -> None:
    ax.set(xlabel="Number of random Cliffords", ylabel=return_label)


def _plot_dots(
    ax: Axes, xs: NDArray[np.float64], ys: NDArray[np.float64], color: str
) -> Line2D:
    """Draw one arm's pale dots behind its mean points."""
    (line,) = ax.plot(xs, ys, ".", color=color, alpha=0.25, markersize=7, zorder=1)
    return line


def _dot_positions(
    depths: NDArray[np.int64], returns: SequenceReturns, arm: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return x and y of one arm's dots, one per sequence and depth."""
    values = returns.values[:, arm]
    return np.tile(depths.astype(float), len(values)), values.ravel()


def _mean_returns(
    returns: SequenceReturns,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Average the measured sequences equally; return (arm, depth) means and shot SEMs.

    The SEM contains no spread between sequences. Points without a measured sequence
    are NaN.
    """
    measured = np.isfinite(returns.values)
    count = np.where(measured.any(axis=0), measured.sum(axis=0), np.nan)
    means = np.where(measured, returns.values, 0).sum(axis=0) / count
    variances = np.where(measured, returns.variances, 0).sum(axis=0)
    return means, np.sqrt(variances) / count
