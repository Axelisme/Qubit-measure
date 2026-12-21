"""Phase analysis and figures shared by both conditional phase experiments."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from textwrap import fill
from typing import Annotated, Literal

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.colors import to_hex
from matplotlib.ticker import MultipleLocator
from numpy.typing import NDArray
from zcu_tools.analysis.fitting import FitQuality, compute_fit_quality
from zcu_tools.cfg_model import FieldMeta
from zcu_tools.experiment.v2.utils.round_zcu import sweep2array
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import CZGate, Pulse, SweepCfg

from zcu_lab.v2.support import live_errorbar
from zcu_lab.v2.support.paired_ramsey import (
    CountQuadratures,
    fit_count_phase_slopes,
    phase_near,
)

logger = logging.getLogger(__name__)

_FIGURE_SIZE = (12, 9)
_CAP_SIZE = 2
_MARKER_SIZE = 4.5
# One color and marker per number of CZs. C0 and C3 are the fitted phase and the result.
_TRAIN_STYLES = (
    ("C4", "o"),
    ("C5", "s"),
    ("C9", "^"),
    ("C1", "D"),
    ("C2", "v"),
    ("C6", "P"),
)


@dataclass(frozen=True)
class ConditionalPhaseOptions:
    """How to turn counts into phases.

    readout_correction acts when both qubits have a 3×3 matrix.
    """

    readout_correction: Annotated[bool, FieldMeta(label="Readout correction")] = True


@dataclass(frozen=True)
class ConditionalPhaseAnalysis:
    """Common CZ drive frequency at which each CZ adds a conditional phase of 180°.

    frequency_mhz is where a cubic through the phase per CZ crosses 180°, and
    frequency_error_mhz its fit standard error. Both are None if there is no single
    supported crossing, and frequency_reason says why. fit_quality describes the
    cubic, or is None without one.
    """

    frequency_mhz: float | None = None
    frequency_error_mhz: float | None = None
    frequency_reason: str | None = None
    fit_quality: FitQuality | None = None


@dataclass(frozen=True)
class SpectatorProjections:
    """Target P(e) − P(g) for a target that started in g, with the spectator in g or e.

    values is (2, 2, N, F): spectator g/e, projection X/Y, number of CZs, frequency.
    covariance is (2, N, F, 2, 2): per projection, the shot covariance between the
    two spectator states. X and Y come from different shots. Unmeasured points are NaN.
    """

    values: NDArray[np.float64]
    covariance: NDArray[np.float64]


def validate_scan(
    gate: CZGate.Cfg,
    pulses: Sequence[tuple[Literal["qubit1", "qubit2"], Pulse.Cfg]],
    half_pi: Pulse.Cfg,
    frequency: SweepCfg,
    gate_counts: list[int],
) -> None:
    """Raise ValueError for settings that a conditional phase scan cannot use.

    pulses are the calibrated pulses it plays, each with its qubit; half_pi is the
    target's Xπ/2 among them. Every pulse must share its qubit's CZ generator, the
    Xπ/2 phase must be a number, the frequencies in MHz must increase, and no number
    of CZs may repeat.
    """
    drives = {"qubit1": gate.pulse_qubit1, "qubit2": gate.pulse_qubit2}
    if any(pulse.ch != drives[qubit].ch for qubit, pulse in pulses):
        raise ValueError("CZ, Xπ and Xπ/2 must use the same qubit generator")
    if not isinstance(half_pi.phase, (int, float)) or not np.isfinite(half_pi.phase):
        raise ValueError("Xπ/2 phase must be a finite scalar")
    if np.any(np.diff(sweep2array(frequency)) <= 0):
        raise ValueError("Common frequency coordinates must be strictly increasing")
    if len(set(gate_counts)) != len(gate_counts):
        raise ValueError("Gate counts must be unique")


def start_live_view(
    plots: Plots,
    title: str,
    gate_counts: NDArray[np.int64],
    frequencies: NDArray[np.float64],
) -> Callable[[SpectatorProjections], None]:
    """Show the empty Run figure and return the function that redraws its curves.

    Each number of CZs gets one curve of conditional phase minus 180° per CZ, with
    shot SEM. A curve stays empty until its first round. No fit is made. The
    returned function may be called from any thread.
    """
    fig, ax = plots.subplots(num="phase", figsize=_FIGURE_SIZE, layout="constrained")
    fig.suptitle(title, fontsize=15)
    _format_excess_axis(ax, frequencies)
    ax.set(
        xlabel="Common CZ drive frequency (MHz)",
        ylabel="Conditional phase − 180° × number of CZ (deg)",
    )
    styles = [_train_style(index) for index in range(len(gate_counts))]
    ax.set_prop_cycle(color=[to_hex(color) for color, _ in styles])
    curves = [
        live_errorbar(ax, label=f"{n} CZ", capsize=_CAP_SIZE, marker=marker)
        for n, (_, marker) in zip(gate_counts, styles, strict=True)
    ]
    ax.legend(loc="lower left")
    fig.show()

    @plots.on_plot_thread
    def draw(projections: SpectatorProjections) -> tuple[Artist, ...]:
        excess, sem = _phase_excess(gate_counts, projections)
        return tuple(
            artist
            for curve, value, error in zip(curves, excess, sem, strict=True)
            for artist in curve.set(
                *_wrapped_phase_plot_data(frequencies, value, error)
            )
        )

    return draw


def analyze_phases(
    plots: Plots,
    title: str,
    gate_counts: NDArray[np.int64],
    frequencies: NDArray[np.float64],
    projections: SpectatorProjections,
    groups: Sequence[CountQuadratures],
) -> ConditionalPhaseAnalysis:
    """Fit the phase per CZ at each frequency, find 180° and draw the Analyze figure.

    projections give the points of the Run figure. groups are independent sets of
    projections, each spectator g/e × X/Y × N × F, that share one phase per CZ for
    each spectator state; zero acquired shots leave a number of CZs out. A
    frequency without a fit is skipped. Without a single supported crossing the
    figure keeps the points and gives the reason.
    """
    # 1. Take the phase per CZ of each spectator state, then their difference.
    slopes = fit_count_phase_slopes(gate_counts, *groups)
    phase = phase_near(slopes.slopes_deg[1] - slopes.slopes_deg[0], 180)
    phase_error = np.hypot(*slopes.errors_deg)
    if np.isfinite(phase).any():
        phase, curve, answer = _find_180(frequencies, phase)
    else:
        logger.warning(
            "No phase per CZ: %s", {r for state in slopes.reasons for r in state}
        )
        curve = None
        answer = ConditionalPhaseAnalysis(
            frequency_reason="No frequency has a phase per CZ; measure at least two "
            "numbers of CZs, including neighbours such as 1 and 2"
        )

    # 2. Draw the Run curves above the phase per CZ and its cubic.
    fig, _ = plots.subplots(
        2,
        1,
        num="conditional_phase",
        sharex=True,
        figsize=_FIGURE_SIZE,
        layout="constrained",
        gridspec_kw={"height_ratios": (1.5, 1)},
    )
    top, bottom = fig.axes
    fig.suptitle(f"{title}\n{_headline(answer)}", fontsize=15)
    _format_excess_axis(top, frequencies)
    top.set_ylabel("Conditional phase\n− 180° × number of CZ (deg)")
    excess, sem = _phase_excess(gate_counts, projections)
    for index, n in enumerate(gate_counts):
        color, marker = _train_style(index)
        x, value, error = _wrapped_phase_plot_data(
            frequencies, excess[index], sem[index]
        )
        top.errorbar(
            x,
            value,
            yerr=error,
            fmt=f"{marker}-",
            color=color,
            markersize=_MARKER_SIZE,
            linewidth=1.1,
            capsize=_CAP_SIZE,
            label=f"{n} CZ",
        )
    bottom.errorbar(
        frequencies,
        phase,
        yerr=phase_error,
        fmt="o",
        color="C0",
        markersize=_MARKER_SIZE,
        capsize=_CAP_SIZE,
        label="Phase per CZ ± fit SE",
    )
    if curve is not None:
        bottom.plot(*curve, "k-", label="Cubic fit")
    bottom.axhline(180, color="0.35", ls="--")
    bottom.set(
        xlabel="Common CZ drive frequency (MHz)",
        ylabel="Conditional phase per CZ (deg)",
    )
    if answer.frequency_mhz is not None:
        top.axvline(answer.frequency_mhz, color="C3", ls="--")
        bottom.axvline(
            answer.frequency_mhz, color="C3", ls="--", label="180° frequency"
        )
    fig.legend(loc="outside lower center", ncols=4)
    return answer


def _train_style(index: int) -> tuple[str, str]:
    return _TRAIN_STYLES[index % len(_TRAIN_STYLES)]


def _format_excess_axis(ax: Axes, frequencies: NDArray[np.float64]) -> None:
    """Fix both ranges and mark 0, where every CZ adds exactly 180°."""
    margin = 0.01 * (frequencies[-1] - frequencies[0])
    ax.set_xlim(frequencies[0] - margin, frequencies[-1] + margin)
    ax.set_ylim(-190, 190)
    ax.yaxis.set_major_locator(MultipleLocator(45))
    ax.ticklabel_format(axis="x", useOffset=False)
    ax.axhline(0, color="0.35", ls="--", label="180° per CZ")


def _phase_excess(
    gate_counts: NDArray[np.int64], projections: SpectatorProjections
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the conditional phase beyond 180° per CZ and its shot SEM, both (N, F).

    The conditional phase is the target's phase with the spectator in e minus that
    with it in g. The excess is in [−180, 180) degrees.
    """
    x, y = projections.values[:, 0], projections.values[:, 1]
    length_squared = x**2 + y**2
    length_squared = np.where(length_squared > 0, length_squared, np.nan)
    spectator_g, spectator_e = np.degrees(np.arctan2(y, x))
    # Slope of the phase difference along each projection: + for e, − for g.
    slope = np.stack([-y, x], axis=1) / length_squared[:, None]
    slope[0] *= -1
    variance = np.einsum(
        "aqnf,bqnf,qnfab->nf", slope, slope, projections.covariance, optimize=True
    )
    excess = spectator_e - spectator_g - 180.0 * gate_counts[:, None]
    excess[np.isnan(length_squared).any(axis=0)] = np.nan
    return (
        phase_near(np.asarray(excess, dtype=np.float64), 0),
        np.degrees(np.sqrt(variance)),
    )


def _wrapped_phase_plot_data(
    x: NDArray[np.float64],
    phase_deg: NDArray[np.float64],
    sem_deg: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Insert NaN between neighbouring phases 180° or more apart to break the line.

    The three inputs share one axis in scan order, with NaN for a missing phase. Every
    measured point and error bar stays.
    """
    breaks = np.flatnonzero(np.abs(np.diff(phase_deg)) >= 180) + 1
    return (
        np.insert(x, breaks, np.nan),
        np.insert(phase_deg, breaks, np.nan),
        np.insert(sem_deg, breaks, np.nan),
    )


type _Curve = tuple[NDArray[np.float64], NDArray[np.float64]]


def _find_180(
    frequencies: NDArray[np.float64], phase_deg: NDArray[np.float64]
) -> tuple[NDArray[np.float64], _Curve | None, ConditionalPhaseAnalysis]:
    """Fit one cubic through every finite phase per CZ and find where it is 180°.

    phase_deg is (F,) in any 360° branch, NaN without a fit. Return it on one
    continuous branch, the cubic as (MHz, degrees) for plotting or None, and the
    result. The branch puts the reported crossing at 180°.
    """
    measured = np.flatnonzero(np.isfinite(phase_deg))
    if len(measured) < 5:
        reason = f"Only {len(measured)} frequencies have a phase per CZ; the cubic needs five"
        return phase_deg, None, ConditionalPhaseAnalysis(frequency_reason=reason)
    phase = np.unwrap(phase_deg[measured], period=360)
    jump = np.max(np.abs(np.diff(phase)))
    # Random phases step by more than this somewhere in any scan of useful length.
    if jump > 90:
        reason = (
            f"The phase per CZ jumps by {jump:.0f}° between neighbours; "
            "use more shots or a finer scan"
        )
        return phase_deg, None, ConditionalPhaseAnalysis(frequency_reason=reason)

    # Equal weights: every frequency has the same shots, and the scatter of so few
    # numbers of CZs makes each fit SE a poor weight.
    center = float(np.mean(frequencies[measured]))
    x = frequencies[measured] - center
    cubic, covariance = np.polyfit(x, phase, 3, cov=True)
    quality = compute_fit_quality(
        phase,
        np.asarray(np.polyval(cubic, x), dtype=np.float64),
        dict(zip(("cubic", "quadratic", "linear", "offset"), cubic, strict=True)),
        covariance,
    )

    # A phase of 180° looks the same after any number of full turns.
    turns = np.arange(np.floor(phase.min() / 360) - 1, np.ceil(phase.max() / 360) + 1)
    crossings = [
        (float(root.real), 180 + 360 * turn)
        for turn in turns
        for root in np.roots(cubic - [0, 0, 0, 180 + 360 * turn])
        if root.imag == 0 and x[0] <= root.real <= x[-1]
    ]
    frequency = error = reason = None
    level = 180 + 360 * np.round((np.median(phase) - 180) / 360)
    if not crossings:
        reason = "The phase per CZ does not cross 180° in this scan"
    elif len(crossings) > 1:
        found = ", ".join(f"{center + root:.3f}" for root, _ in sorted(crossings))
        reason = f"The fitted phase per CZ crosses 180° more than once: {found} MHz"
    else:
        ((root, level),) = crossings
        if _crosses(x, phase - level, measured, root):
            powers = root ** np.arange(3, -1, -1)
            steepness = abs(float(np.polyval(np.polyder(cubic), root)))
            frequency = center + root
            error = float(np.sqrt(powers @ covariance @ powers)) / steepness
        else:
            reason = (
                f"The cubic reaches 180° at {center + root:.3f} MHz, but no "
                "neighbouring points cross 180° there"
            )
    continuous = np.full_like(phase_deg, np.nan)
    continuous[measured] = phase - level + 180
    dense = np.linspace(x[0], x[-1], 401)
    curve = (center + dense, np.polyval(cubic, dense) - level + 180)
    return (
        continuous,
        curve,
        ConditionalPhaseAnalysis(frequency, error, reason, quality),
    )


def _crosses(
    x: NDArray[np.float64],
    excess: NDArray[np.float64],
    measured: NDArray[np.intp],
    root: float,
) -> bool:
    """Tell whether the points around root start and end on opposite sides of 0.

    x and excess are the measured points and measured their indices in the scan. Only
    the points up to the nearest gap on each side of root count, so a True means
    that two neighbouring points really cross.
    """
    gaps = np.flatnonzero(np.diff(measured) > 1) + 1
    for points in np.split(np.arange(len(x)), gaps):
        first, last = points[0], points[-1]
        if x[first] <= root <= x[last]:
            return bool(excess[first] * excess[last] < 0)
    return False


def _headline(answer: ConditionalPhaseAnalysis) -> str:
    """Give the frequency with its fit standard error, or why it is missing."""
    if answer.frequency_mhz is None:
        return fill(f"No 180° frequency: {answer.frequency_reason}", width=105)
    return (
        f"180° frequency = {answer.frequency_mhz:.4f} ± "
        f"{answer.frequency_error_mhz:.2g} MHz"
    )
