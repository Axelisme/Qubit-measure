"""Phase analysis shared by both conditional phase experiments."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import gcd
from textwrap import fill
from typing import Annotated, Literal

import numpy as np
from numpy.typing import NDArray
from zcu_tools.cfg_model import FieldMeta
from zcu_tools.experiment.v2.utils.round_zcu import sweep2array
from zcu_tools.program.v2 import CZGate, Pulse, SweepCfg

from zcu_lab.v2.support.paired_ramsey import phase_near

from ._value_text import with_error

# RMS distance of the curves from 180° per CZ above which no frequency is reported.
# Usable scans stay below 6° and scans that miss the frequency are near 90°.
MAX_DISTANCE_DEG = 10.0


@dataclass(frozen=True)
class ConditionalPhaseOptions:
    """How to turn counts into phases.

    readout_correction uses both terminal tables if usable. The heralded
    entry still uses its circle calibration tables.
    """

    readout_correction: Annotated[bool, FieldMeta(label="Readout correction")] = True


@dataclass(frozen=True)
class ConditionalPhaseAnalysis:
    """Common CZ drive frequency at which each CZ adds a conditional phase of 180°.

    frequency_mhz is where the curves of all numbers of CZs together come closest to
    180° per CZ, and frequency_error_mhz its 1σ error from shot noise. distance_deg is
    the RMS distance of the curves from 180° per CZ at that frequency. All three are
    None if no frequency can be trusted, and frequency_reason says why.
    """

    frequency_mhz: float | None = None
    frequency_error_mhz: float | None = None
    distance_deg: float | None = None
    frequency_reason: str | None = None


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


def phase_excess(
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


def wrapped_phase_plot_data(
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


def distance_from_180(excess: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the RMS excess phase of all curves at each frequency, in degrees.

    excess is (N, F). A number of CZs without any data is left out, and a frequency
    that misses one of the others is NaN.
    """
    return _rms(excess[_has_data(excess)])


def _has_data(excess: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Tell which numbers of CZs have a phase at any frequency; excess is (N, F)."""
    return np.asarray(np.isfinite(excess).any(axis=1), dtype=np.bool_)


def _rms(excess: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the root mean square over the first axis, NaN where any value is."""
    if len(excess) == 0:
        return np.full(excess.shape[1:], np.nan)
    return np.sqrt(np.mean(excess**2, axis=0))


def _count_problem(gate_counts: NDArray[np.int64]) -> str | None:
    """Tell why these numbers of CZs cannot single out 180° per CZ, or None if they can."""
    if len(gate_counts) < 2:
        return "At least two numbers of CZs must be measured"
    divisor = gcd(*gate_counts.tolist())
    if divisor > 1:
        return (
            f"All numbers of CZs are multiples of {divisor}, so other phases per CZ "
            "look like 180°; add 1 CZ"
        )
    return None


def closest_to_180(
    gate_counts: NDArray[np.int64],
    frequencies: NDArray[np.float64],
    excess: NDArray[np.float64],
    sem: NDArray[np.float64],
) -> ConditionalPhaseAnalysis:
    """Find the frequency at which all curves together are closest to 0 excess phase.

    excess and its shot SEM are (N, F) in degrees within ±180, NaN where unmeasured.
    The mean square distance is smoothed over about one point, and a parabola through
    its lowest point and both neighbours gives the frequency between the points. No
    curve is fitted, so their shape away from that frequency does not matter. A number
    of CZs without any data is left out. If no frequency can be trusted, the result
    gives the reason.
    """
    # 1. Use every number of CZs that has data.
    used = _has_data(excess)
    excess, sem = excess[used], sem[used]
    problem = _count_problem(gate_counts[used])
    if problem is not None:
        return _no_frequency(problem)

    # 2. Smooth the mean square distance with a Gaussian of one scan step, so that shot
    # noise does not choose between neighbours.
    square = np.mean(excess**2, axis=0)
    points = np.flatnonzero(np.isfinite(square))
    if len(points) == 0:
        return _no_frequency("No frequency has data for every number of CZs")
    smoothing = np.exp(-0.5 * (points[:, None] - points) ** 2)
    smoothing /= smoothing.sum(axis=1, keepdims=True)
    smooth = smoothing @ square[points]
    lowest = int(np.argmin(smooth))
    best = int(points[lowest])
    where = f"The curves come closest to 180° per CZ at {frequencies[best]:.3f} MHz"
    if lowest in (0, len(points) - 1):
        return _no_frequency(f"{where}, at the edge of the scan; move or widen it")
    around = slice(lowest - 1, lowest + 2)
    if not np.array_equal(points[around], [best - 1, best, best + 1]):
        return _no_frequency(f"{where}, but a point next to it is missing")

    # 3. The parabola's lowest point, and how it moves with each measured phase.
    left, middle, right = smooth[around]
    bend = left - 2 * middle + right
    shift = 0.5 * (left - right) / bend
    step = float(frequencies[best + 1] - frequencies[best])
    frequency = float(frequencies[best] + step * shift)
    shift_per_smooth = np.array([0.5 - shift, 2 * shift, -0.5 - shift]) / bend
    smooth_per_phase = smoothing[around][:, None] * 2 * excess[:, points] / len(excess)
    shift_per_phase = np.einsum("s,snf->nf", shift_per_smooth, smooth_per_phase)
    error = step * float(np.linalg.norm(shift_per_phase * sem[:, points]))

    # 4. The curves must really meet there. Join each across the shorter arc.
    before = best if shift >= 0 else best - 1
    turn = phase_near(excess[:, before + 1] - excess[:, before], 0)
    distance = float(_rms(phase_near(excess[:, before] + shift % 1 * turn, 0)))
    if distance > MAX_DISTANCE_DEG:
        return _no_frequency(
            f"{where}, but are still {distance:.0f}° away; the limit is "
            f"{MAX_DISTANCE_DEG:.0f}°"
        )
    return ConditionalPhaseAnalysis(frequency, error, distance)


def _no_frequency(reason: str) -> ConditionalPhaseAnalysis:
    return ConditionalPhaseAnalysis(frequency_reason=reason)


def frequency_text(answer: ConditionalPhaseAnalysis) -> str:
    """Give the frequency with its shot error, or why it is missing."""
    if answer.frequency_mhz is None or answer.frequency_error_mhz is None:
        return fill(f"No 180° frequency: {answer.frequency_reason}", width=105)
    return f"180° frequency = {with_error(answer.frequency_mhz, answer.frequency_error_mhz)} MHz"
