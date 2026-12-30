"""Physical pulse declarations for scenes on a fixed model."""

from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from math import isfinite
from typing import Protocol

import numpy as np
from zcu_tools.simulate.evolution import (
    DriveTrack,
    EnvelopeSpec,
    FluxLevel,
    FluxSchedule,
    FluxWaveform,
    ModelSource,
    SecularModel,
    TimelineBatch,
)

from tools.family_pareto_inputs import SceneDeclaration

CONSTANT = EnvelopeSpec("constant")

PHASE_STEP_RAD = 2.39996322
"""Phase step between scan points that repeats no phase a cache could reuse."""


def gaussian(duration_ns: float, sigma_ns: float, knots: int) -> EnvelopeSpec:
    """Return a centered unit Gaussian sampled at knots even times."""
    times = np.linspace(0.0, duration_ns, knots)
    values = np.exp(-0.5 * ((times - duration_ns / 2) / sigma_ns) ** 2)
    return EnvelopeSpec("sampled", values.astype(complex), times)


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


Shot = tuple[FeaturePulse, ...]


class FixedModel(Protocol):
    """Model parameters written in the scene module, independent of lab settings."""

    @property
    def dc_level(self) -> FluxLevel:
        """The flux level that sets the bath and calibrates the pulses."""
        ...

    def source(self) -> ModelSource:
        """Build a fresh model and its initial density; the caller closes it."""
        ...


def fixed_scene(
    model: FixedModel,
    points: Sequence[Shot] | Callable[[SecularModel], Sequence[Shot]],
    end_ns: float,
    *,
    flux_waveform: FluxWaveform | None = None,
) -> SceneDeclaration:
    """Build the scene that plays points on model, each shot ending at end_ns.

    points may be a function of the energy-basis model at the DC level, for
    pulses set by an absolute carrier. The caller closes the source of the
    returned scene; on failure it is closed here. feature_batch describes the
    other arguments and the errors.
    """
    with ExitStack() as stack:
        source = model.source()
        stack.callback(source.close)
        batch = feature_batch(
            source,
            points(source.model(model.dc_level)) if callable(points) else points,
            level=model.dc_level,
            end_ns=end_ns,
            flux_waveform=flux_waveform,
        )
        stack.pop_all()
    return SceneDeclaration(source, batch)


def feature_batch(
    source: ModelSource,
    points: Sequence[Shot],
    *,
    level: FluxLevel,
    end_ns: float,
    flux_waveform: FluxWaveform | None = None,
) -> TimelineBatch:
    """Build a physical timeline without a program compiler or readout controls.

    source supplies the model at level and the DC-basis initial density. points
    holds independent shots in order, with the same number of pulse slots and
    port per slot. In each shot, overlapping pulses add and intervals with no
    active pulse are idle. end_ns is the common evaluation time and may include
    trailing idle. Empty shots are undriven. flux_waveform optionally supplies
    absolute flux samples in shot order; source must then hold the exact
    Hamiltonian expansion. level still sets the bath and the pulse calibration,
    even when the waveform varies. Invalid slots, waveform, timing, port,
    transition, carrier or zero matrix element raises ValueError. Missing
    expansion raises ValueError. The caller retains source ownership; no
    evolution runs.
    """
    if not isfinite(end_ns) or end_ns <= 0:
        raise ValueError("feature end_ns must be positive and finite")
    if flux_waveform is not None:
        # Reject a missing expansion here; the timeline only stores the waveform.
        source.flux_expansion()
    model = source.model(level)
    tracks = tuple(
        _pulse_track(model, slot, end_ns) for slot in zip(*points, strict=True)
    )
    count = len(points)
    return TimelineBatch(
        np.arange(count),
        tracks,
        FluxSchedule(np.arange(count + 1), np.zeros(count), np.array([level] * count)),
        np.full(count, end_ns),
        flux_waveform=flux_waveform,
    )


def _pulse_track(
    model: SecularModel, pulses: tuple[FeaturePulse, ...], end_ns: float
) -> DriveTrack:
    port = pulses[0].port
    if any(pulse.port != port for pulse in pulses):
        raise ValueError("each feature pulse slot must use the same port across points")
    carrier, amplitude = zip(
        *(_drive_coordinates(model, pulse, end_ns) for pulse in pulses), strict=True
    )
    return DriveTrack(
        port,
        np.array([pulse.start_ns for pulse in pulses]),
        np.array([pulse.duration_ns for pulse in pulses]),
        np.array(carrier),
        np.array([pulse.phase_rad for pulse in pulses]),
        np.array(amplitude),
        tuple(pulse.envelope for pulse in pulses),
        np.arange(len(pulses)),
        np.ones(len(pulses), dtype=bool),
    )


def _drive_coordinates(
    model: SecularModel, pulse: FeaturePulse, end_ns: float
) -> tuple[float, float]:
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
    return carrier, pulse.coupling_ghz / element
