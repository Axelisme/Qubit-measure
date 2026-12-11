"""Physical pulse declarations for fixed-model Pareto sequences."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from zcu_tools.simulate.evolution import (
    DriveTrack,
    EnvelopeSpec,
    FluxLevel,
    FluxSchedule,
    ModelSource,
    SecularModel,
    TimelineBatch,
)


@dataclass(frozen=True)
class FeaturePulse:
    """One tone with explicit shot timing and model-relative drive coordinates.

    port names a model drive. transition is (lower, upper) energy-state indices.
    coupling_ghz is the nonnegative magnitude of the co-rotating Hamiltonian
    matrix element at unit envelope. detuning_ghz is carrier minus the transition
    energy gap. phase_rad is the carrier phase at shot t=0, not at pulse start.
    start_ns is the nonnegative shot time and duration_ns the positive support.
    envelope holds the dimensionless, pulse-local waveform.
    """

    port: str
    transition: tuple[int, int]
    coupling_ghz: float
    detuning_ghz: float
    phase_rad: float
    start_ns: float
    duration_ns: float
    envelope: EnvelopeSpec


def feature_batch(
    source: ModelSource,
    pulses: tuple[FeaturePulse, ...],
    *,
    level: FluxLevel,
    end_ns: float,
) -> TimelineBatch:
    """Build a one-point timeline with no program compiler or readout controls.

    source supplies the model at the constant flux level and the shot's initial
    DC-basis density. Each pulse is an independent support; simultaneous pulses
    add and intervals with no active pulse are idle. end_ns is the evaluation
    time and may include trailing idle. Empty pulses declare an idle shot.
    Invalid timing, port, transition, carrier or zero matrix element raises
    ValueError. The caller retains source ownership; no evolution runs.
    """
    if not isfinite(end_ns) or end_ns <= 0:
        raise ValueError("feature end_ns must be positive and finite")
    model = source.model(level)
    tracks = tuple(_pulse_track(model, pulse, end_ns) for pulse in pulses)
    return TimelineBatch(
        np.array([0]),
        tracks,
        FluxSchedule(np.array([0, 1]), np.array([0.0]), np.array([level])),
        np.array([end_ns]),
    )


def _pulse_track(model: SecularModel, pulse: FeaturePulse, end_ns: float) -> DriveTrack:
    if not (
        0 <= pulse.start_ns < end_ns
        and pulse.duration_ns > 0
        and pulse.start_ns + pulse.duration_ns <= end_ns
    ):
        raise ValueError("feature pulse support must be positive and inside the shot")
    if (
        pulse.envelope.kind == "sampled"
        and pulse.envelope.sample_ns[-1] > pulse.duration_ns
    ):
        raise ValueError("feature envelope knots must lie inside the pulse support")
    if not isfinite(pulse.coupling_ghz) or pulse.coupling_ghz < 0:
        raise ValueError("feature coupling must be nonnegative and finite")
    lower, upper = pulse.transition
    energies = model.energies_ghz
    if not 0 <= lower < upper < len(energies):
        raise ValueError(f"invalid feature transition: {pulse.transition}")
    carrier = float(energies[upper] - energies[lower]) + pulse.detuning_ghz
    if not isfinite(carrier) or carrier <= 0:
        raise ValueError("feature carrier must be positive and finite")
    drive = next((drive for drive in model.drives if drive.name == pulse.port), None)
    if drive is None:
        raise ValueError(f"unknown feature drive port: {pulse.port}")
    # The raising matrix element co-rotates with the exp(-iθ) drive component.
    element = abs(
        (drive.in_phase_ghz[upper, lower] + 1j * drive.quadrature_ghz[upper, lower]) / 2
    )
    if element == 0:
        raise ValueError(
            f"zero co-rotating matrix element: {pulse.port} {pulse.transition}"
        )
    return DriveTrack(
        pulse.port,
        np.array([pulse.start_ns]),
        np.array([pulse.duration_ns]),
        np.array([carrier]),
        np.array([pulse.phase_rad]),
        np.array([pulse.coupling_ghz / element]),
        (pulse.envelope,),
        np.array([0]),
        np.array([True]),
    )
