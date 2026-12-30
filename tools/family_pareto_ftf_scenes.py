"""Scenes on the F1–coupler–F2 model, with one Purcell bath channel per cavity.

To add a scene, write one @published_scene function here and publish it with
tools.family_pareto_scenarios. Its name, reason and numbers live nowhere else.
Couplings are magnitudes of the co-rotating matrix element, and every carrier
phase is taken at the start of the shot (see FeaturePulse).
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import partial
from math import tau
from pathlib import Path

import numpy as np
from zcu_tools.simulate.evolution import (
    EnvelopeSpec,
    FluxLevel,
    FluxWaveform,
    ModelSource,
)
from zcu_tools.simulators.ftf.config import parse_ftf
from zcu_tools.simulators.ftf.environment.numeric import (
    drive_sources,
    joint_parameters,
    resonators,
)
from zcu_tools.simulators.ftf.physics import JointModel, model_source

from tools.family_pareto_features import FeaturePulse, Shot, fixed_scene
from tools.family_pareto_inputs import SceneDeclaration, published_scene
from tools.family_pareto_settings import FTF_MODEL

_DC: FluxLevel = (0, 0, 0)
_F1 = "f1_charge"
_F2 = "f2_charge"
_CONSTANT = EnvelopeSpec("constant")
_PHASE_STEP_RAD = 2.39996322


@dataclass(frozen=True)
class _FixedFTF:
    """FTF_MODEL at one DC flux and dimension.

    superposition names two DC eigenstates that share the initial state equally;
    None starts from the DC Gibbs density. moving_flux adds the Hamiltonian
    expansion that a flux waveform needs.
    """

    dc_flux_phi0: tuple[float, float, float]
    retained_levels: int
    superposition: tuple[int, int] | None = None
    moving_flux: bool = False

    @property
    def dc_level(self) -> FluxLevel:
        return _DC

    def source(self) -> ModelSource:
        settings = parse_ftf(FTF_MODEL)
        joint = JointModel(
            replace(joint_parameters(settings), retained_levels=self.retained_levels),
            np.array(self.dc_flux_phi0),
            temperature_k=settings.chip.temperature_k,
        )
        drives, cavities = drive_sources(settings, joint), resonators(settings)
        if self.superposition is None:
            return model_source(joint, drives, resonators=cavities)
        ket = np.zeros(self.retained_levels, dtype=complex)
        ket[list(self.superposition)] = 1.0 / np.sqrt(2.0)
        return ModelSource(
            np.outer(ket, ket.conj()),
            partial(joint.secular_model, sources=drives, resonators=cavities),
            joint.flux_expansion() if self.moving_flux else None,
        )


_NOMINAL = _FixedFTF((0.48, 0.20, 0.49), 32)
# The fixed operating point keeps the two nonzero DC biases of the original run.
# One bath jump takes 4→1 and 6→3 together, so it moves 4–6 coherence to 1–3.
_WITNESS = _FixedFTF((0.499998008, 0.20047976, 0.49999864), 24, (4, 6))


def _gaussian(shot_ns: float, sigma_ns: float, knots: int) -> EnvelopeSpec:
    times = np.linspace(0.0, shot_ns, knots)
    values = np.exp(-0.5 * ((times - shot_ns / 2) / sigma_ns) ** 2)
    return EnvelopeSpec("sampled", values.astype(complex), times)


@published_scene(
    "feature_ftf_mixed_shaped",
    default=True,
)
def ftf_mixed_shaped() -> SceneDeclaration:
    """Purcell-on FTF aligned Gaussian pair."""
    shot_ns = 100.0
    envelope = _gaussian(shot_ns, 25.0, 33)
    shot = (
        FeaturePulse(_F1, (0, 2), 0.0025, 0.0, 0.0, 0.0, shot_ns, envelope),
        FeaturePulse(_F2, (0, 1), 0.0025, 0.0, 0.0, 0.0, shot_ns, envelope),
    )
    return fixed_scene(_NOMINAL, (shot,), shot_ns)


# Both B2 scenes keep the calibrated detunings and length of the original run.
_B2_SHOT_NS = 413.9957264957265
_B2_F2_DETUNING_GHZ = -6.03475551197441e-7


@published_scene(
    "b2-ftf-q2-constant",
    default=True,
)
def b2_ftf_q2_constant() -> SceneDeclaration:
    """B2 common-bath coherence witness, constant F2 with per-cavity Purcell."""
    pulse = FeaturePulse(
        _F2,
        (0, 1),
        0.0012090299648583258,
        _B2_F2_DETUNING_GHZ,
        0.0,
        0.0,
        _B2_SHOT_NS,
        _CONSTANT,
    )
    return fixed_scene(_WITNESS, ((pulse,),), _B2_SHOT_NS)


@published_scene(
    "b2-ftf-overlap-sampled",
    default=True,
)
def b2_ftf_overlap_sampled() -> SceneDeclaration:
    """B2 common-bath coherence witness, sampled pair with per-cavity Purcell."""
    table = Path(__file__).parent / "data/family_pareto/b2-sampled-envelopes.csv.gz"
    times, q1, q2 = np.loadtxt(table, delimiter=",", unpack=True)
    shot = tuple(
        FeaturePulse(
            port,
            transition,
            coupling,
            detuning,
            0.0,
            0.0,
            _B2_SHOT_NS,
            EnvelopeSpec("sampled", values.astype(np.complex128), times),
        )
        for port, transition, coupling, detuning, values in (
            (_F1, (0, 2), 0.0020965313540373042, -1.2965900728079127e-6, q1),
            (_F2, (0, 1), 0.002418207525390809, _B2_F2_DETUNING_GHZ, q2),
        )
    )
    return fixed_scene(_WITNESS, (shot,), _B2_SHOT_NS)


# ADR-0096 (Family retention) governs the next four advantage candidates.
@published_scene(
    "feature_multitone_rwa_ftf_gaussian_scan",
)
def multitone_rwa_ftf_gaussian_scan() -> SceneDeclaration:
    """multitone_rwa admits weak aligned 100 ns FTF Gaussians on distinct charge ports;
    24 resonant shots share their envelope and starting density.
    """
    shot_ns, sigma_ns, knots, point_count = 100.0, 25.0, 33, 24
    coupling_range_ghz = (0.00015, 0.0000375)
    tones = ((_F1, (0, 2), _PHASE_STEP_RAD), (_F2, (0, 1), _PHASE_STEP_RAD + 1.113))
    envelope = _gaussian(shot_ns, sigma_ns, knots)
    points = tuple(
        tuple(
            FeaturePulse(
                port,
                transition,
                float(coupling),
                0.0,
                (index * phase_step) % tau,
                0.0,
                shot_ns,
                envelope,
            )
            for port, transition, phase_step in tones
        )
        for index, coupling in enumerate(np.linspace(*coupling_range_ghz, point_count))
    )
    return fixed_scene(_NOMINAL, points, shot_ns)


def _f1_plateaus(
    shot_ns: float,
    coordinates: Sequence[tuple[float, float, float]],
) -> SceneDeclaration:
    """Play one constant 0→2 tone on F1 per shot.

    coordinates gives each shot's coupling (GHz), detuning (GHz) and phase (rad).
    """
    points = tuple(
        (FeaturePulse(_F1, (0, 2), coupling, detuning, phase, 0.0, shot_ns, _CONSTANT),)
        for coupling, detuning, phase in coordinates
    )
    return fixed_scene(_NOMINAL, points, shot_ns)


@published_scene(
    "feature_dyson_ftf_phase_sweep",
)
def dyson_ftf_phase_sweep() -> SceneDeclaration:
    """Dyson admits weak resonant 8 ns F1 plateaus on the 32-level FTF model; 24 phase
    points share the starting density, and single-tone RWA is refused.
    """
    coupling_ghz, point_count = 0.00015, 24
    return _f1_plateaus(
        8.0,
        [
            (coupling_ghz, 0.0, (point * _PHASE_STEP_RAD) % tau)
            for point in range(point_count)
        ],
    )


@published_scene(
    "feature_dyson_ftf_detuned_plateau",
)
def dyson_ftf_detuned_plateau() -> SceneDeclaration:
    """Dyson admits a 32 ns FTF F1 plateau at 0.5 MHz and -25 MHz detuning; single-tone
    RWA is refused at this coordinate.
    """
    coupling_ghz, detuning_ghz = 0.0005, -0.025
    return _f1_plateaus(
        32.0,
        [(coupling_ghz, detuning_ghz, 0.0)],
    )


@published_scene(
    "feature_dyson_ftf_low_power_spectrum",
    default=True,
)
def dyson_ftf_low_power_spectrum() -> SceneDeclaration:
    """Weak F1 probes scan both sides of resonance at two powers. All 202 plateaus pass
    Dyson admission at budget 1e-3 and share one DC start; single-tone RWA exceeds
    its retained dimension limit.
    """
    couplings_ghz, detuning_scan = (0.0000035, 0.000007), (-0.00075, 0.00075, 101)
    coordinates = [
        (coupling, float(detuning), 0.0)
        for coupling in couplings_ghz
        for detuning in np.linspace(*detuning_scan)
    ]
    return _f1_plateaus(
        1000.0,
        coordinates,
    )


def _coupler_ramp(shot_ns: float, shot: Shot) -> SceneDeclaration:
    """Move the coupler flux once over the shot, along nine smoothstep samples."""
    # A small excursion keeps the bath transfer apart from nonadiabatic motion.
    excursion_phi0 = 5e-5
    fraction = np.linspace(0.0, 1.0, 9)
    flux = np.tile(_WITNESS.dc_flux_phi0, (len(fraction), 1))
    flux[:, 1] += excursion_phi0 * fraction**2 * (3.0 - 2.0 * fraction)
    return fixed_scene(
        replace(_WITNESS, moving_flux=True),
        (shot,),
        shot_ns,
        flux_waveform=FluxWaveform(
            np.array([0, len(fraction)]), fraction * shot_ns, flux
        ),
    )


@published_scene(
    "b3-ftf-flux-ramp",
    default=True,
)
def b3_ftf_flux_ramp() -> SceneDeclaration:
    """Continuous coupler flux with common-bath coherence transfer."""
    return _coupler_ramp(256.0, ())


@published_scene(
    "b3-ftf-driven-flux",
    default=True,
)
def b3_ftf_driven_flux() -> SceneDeclaration:
    """Continuous coupler flux with common-bath coherence transfer."""
    shot_ns, coupling_ghz, detuning_ghz = 192.0, 0.0006, -0.005
    tone = FeaturePulse(
        _F2, (0, 1), coupling_ghz, detuning_ghz, 0.0, 0.0, shot_ns, _CONSTANT
    )
    return _coupler_ramp(
        shot_ns,
        (tone,),
    )


# B4 and B5 stretch one shaped or constant segment over the whole witness shot.
_F2_SHOT_NS = 512.0


def _f2_segment(
    points: Sequence[Sequence[tuple[float, float, float, EnvelopeSpec]]],
) -> SceneDeclaration:
    """Play 0→1 tones on F2, each over the whole 512 ns shot.

    points gives, per shot, every tone's coupling (GHz), detuning (GHz), phase
    (rad) and envelope.
    """
    return fixed_scene(
        _WITNESS,
        tuple(
            tuple(
                FeaturePulse(
                    _F2, (0, 1), coupling, detuning, phase, 0.0, _F2_SHOT_NS, envelope
                )
                for coupling, detuning, phase, envelope in tones
            )
            for tones in points
        ),
        _F2_SHOT_NS,
    )


@published_scene(
    "b5-ftf-gaussian-train",
    default=True,
)
def b5_ftf_gaussian_train() -> SceneDeclaration:
    """Single-segment F2 shaping with common-bath coherence transfer for shaped_sambe."""
    centers_ns, sigma_ns, coupling_ghz = (64.0, 192.0, 320.0, 448.0), 24.0, 0.00015
    times_ns = np.linspace(0.0, _F2_SHOT_NS, 129)
    offsets = times_ns[:, None] - np.asarray(centers_ns)
    values = np.exp(-0.5 * (offsets / sigma_ns) ** 2).sum(axis=1)
    envelope = EnvelopeSpec("sampled", values.astype(complex), times_ns)
    return _f2_segment(
        [[(coupling_ghz, 0.0, 0.0, envelope)]],
    )


@published_scene(
    "b5-ftf-short-gaussians",
    default=True,
)
def b5_ftf_short_gaussians() -> SceneDeclaration:
    """Single-segment F2 shaping with common-bath coherence transfer for period_table."""
    coupling_ghz, center_ns, sigmas_ns = 0.000075, _F2_SHOT_NS / 2, (4.0, 5.0, 6.0)
    phases_rad = tuple(index * _PHASE_STEP_RAD for index in range(len(sigmas_ns)))
    offsets_ns = np.arange(-24.0, 25.0)
    # Taper the Gaussian tails without constant spans that split the shot.
    times_ns = np.concatenate(([0.0], center_ns + offsets_ns, [_F2_SHOT_NS]))
    envelopes = [
        EnvelopeSpec(
            "sampled",
            np.concatenate(
                ([0j], np.exp(-0.5 * (offsets_ns / sigma) ** 2).astype(complex), [0j])
            ),
            times_ns,
        )
        for sigma in sigmas_ns
    ]
    return _f2_segment(
        [
            [(coupling_ghz, 0.0, phase, envelope)]
            for phase, envelope in zip(phases_rad, envelopes, strict=True)
        ],
    )


@published_scene(
    "b4-ftf-long-gaussian",
    default=True,
)
def b4_ftf_long_gaussian() -> SceneDeclaration:
    """Single-segment F2 common-bath coherence transfer for single_tone_gate."""
    sigma_ns, knots, coupling_ghz, phase_rad = 128.0, 33, 0.00005, 0.7
    envelope = _gaussian(_F2_SHOT_NS, sigma_ns, knots)
    return _f2_segment(
        [[(coupling_ghz, 0.0, phase_rad, envelope)]],
    )


@published_scene(
    "b4-ftf-same-port-tones",
    default=True,
)
def b4_ftf_same_port_tones() -> SceneDeclaration:
    """Single-segment F2 common-bath coherence transfer for common_frame."""
    couplings_ghz, detunings_ghz = (0.00005, 0.000005), (0.0, 0.05)
    phases_rad = (0.7, 1.2)
    tones = [
        (coupling, detuning, phase, _CONSTANT)
        for coupling, detuning, phase in zip(
            couplings_ghz, detunings_ghz, phases_rad, strict=True
        )
    ]
    return _f2_segment(
        [tones],
    )
