"""Fixed feature scenes for the Purcell-on F1–coupler–F2 model."""

from contextlib import ExitStack
from functools import partial
from math import tau
from pathlib import Path

import numpy as np
from zcu_tools.simulate.evolution import EnvelopeSpec, ModelSource
from zcu_tools.simulators.ftf.config import parse_ftf
from zcu_tools.simulators.ftf.environment.numeric import (
    drive_sources,
    joint_parameters,
    resonators,
)
from zcu_tools.simulators.ftf.physics import JointModel, model_source

from tools.family_pareto_features import FeaturePulse, feature_batch
from tools.family_pareto_inputs import Input, Scene
from tools.family_pareto_settings import FTF_MODEL

FTF_MIXED_SHAPED = "feature_ftf_mixed_shaped"
B2_FTF_CONSTANT = "b2-ftf-q2-constant"
B2_FTF_SAMPLED = "b2-ftf-overlap-sampled"
MULTITONE_RWA_FTF_GAUSSIAN_SCAN = "feature_multitone_rwa_ftf_gaussian_scan"
DYSON_FTF_PHASE_SWEEP = "feature_dyson_ftf_phase_sweep"
DYSON_FTF_DETUNED_PLATEAU = "feature_dyson_ftf_detuned_plateau"
DYSON_FTF_LOW_POWER_SPECTRUM = "feature_dyson_ftf_low_power_spectrum"
_DC = (0, 0, 0)
_NOMINAL_FLUX_PHI0 = (0.48, 0.20, 0.49)
_F1 = "f1_charge"
_F2 = "f2_charge"
# B2's fixed operating point includes the two original nonzero DC biases.
_B2_FLUX_PHI0 = (0.499998008, 0.20047976, 0.49999864)
_B2_DURATION_NS = 413.9957264957265
_B2_RETENTION = 24
_B2_COHERENT_STATES = (4, 6)
_B2_ENVELOPES = (
    Path(__file__).resolve().parent / "data/family_pareto/b2-sampled-envelopes.csv.gz"
)


def _source(
    dc_flux_phi0: tuple[float, float, float],
    retained: int,
    *,
    superposition: tuple[int, int] | None = None,
) -> ModelSource:
    settings = parse_ftf(FTF_MODEL)
    truncation = settings.numerics.truncation.model_copy(
        update={"retained_levels": retained}
    )
    settings = settings.model_copy(
        update={
            "numerics": settings.numerics.model_copy(update={"truncation": truncation})
        }
    )
    joint = JointModel(
        joint_parameters(settings),
        np.array(dc_flux_phi0),
        temperature_k=settings.chip.temperature_k,
    )
    drives, cavities = drive_sources(settings, joint), resonators(settings)
    if superposition is None:
        return model_source(joint, drives, resonators=cavities)
    ket = np.zeros(retained, dtype=complex)
    ket[list(superposition)] = 1.0 / np.sqrt(2.0)
    return ModelSource(
        np.outer(ket, ket.conj()),
        partial(joint.secular_model, sources=drives, resonators=cavities),
    )


def _gaussian_pair(shot_ns: float) -> tuple[FeaturePulse, ...]:
    times = np.linspace(0.0, shot_ns, 33)
    center = times - shot_ns / 2
    gaussian = np.exp(-0.5 * (center / 25.0) ** 2)
    pair = EnvelopeSpec("sampled", gaussian.astype(np.complex128), times)
    return (
        FeaturePulse(_F1, (0, 2), 0.0025, 0.0, 0.0, 0.0, shot_ns, pair),
        FeaturePulse(_F2, (0, 1), 0.0025, 0.0, 0.0, 0.0, shot_ns, pair),
    )


def ftf_mixed_shaped_input() -> Input:
    """Declare one aligned Gaussian pair at fixed flux with per-cavity Purcell.

    Start at the 32-level DC Gibbs density and anchor both carrier phases at
    shot t=0. Each build transfers a fresh source to the caller, who must close
    it. Model and timeline validation errors propagate; no compilation or
    evolution runs.
    """
    shot_ns = 100.0
    families = ("multitone_gate", "dop853")

    def build() -> Scene:
        with ExitStack() as stack:
            source = _source(_NOMINAL_FLUX_PHI0, 32)
            stack.callback(source.close)
            batch = feature_batch(
                source, _gaussian_pair(shot_ns), level=_DC, end_ns=shot_ns
            )
            stack.pop_all()
        return Scene(FTF_MIXED_SHAPED, source, batch, families)

    return Input(
        FTF_MIXED_SHAPED,
        build,
        "Purcell-on FTF aligned Gaussian pair",
        category="real",
        expected_routes={family: {family: (1, shot_ns)} for family in families},
        manifest={
            "dc_flux_phi0": _NOMINAL_FLUX_PHI0,
            "retained_levels": 32,
            "initial_density": "DC Gibbs",
            "purcell": "one bath channel per cavity",
            "pulse_sequence": "aligned Gaussian pair",
            "shot_ns": shot_ns,
            "phase_origin_ns": 0.0,
        },
    )


def _b2_pulses(*, sampled: bool) -> tuple[FeaturePulse, ...]:
    # Use the B2 detunings and co-rotating matrix elements at unit envelope.
    q1_detuning, q2_detuning = -1.2965900728079127e-6, -6.03475551197441e-7
    if not sampled:
        return (
            FeaturePulse(
                _F2,
                (0, 1),
                0.0012090299648583258,
                q2_detuning,
                0.0,
                0.0,
                _B2_DURATION_NS,
                EnvelopeSpec("constant"),
            ),
        )
    times, q1, q2 = np.loadtxt(_B2_ENVELOPES, delimiter=",", unpack=True)
    return (
        FeaturePulse(
            _F1,
            (0, 2),
            0.0020965313540373042,
            q1_detuning,
            0.0,
            0.0,
            _B2_DURATION_NS,
            EnvelopeSpec("sampled", q1.astype(np.complex128), times),
        ),
        FeaturePulse(
            _F2,
            (0, 1),
            0.002418207525390809,
            q2_detuning,
            0.0,
            0.0,
            _B2_DURATION_NS,
            EnvelopeSpec("sampled", q2.astype(np.complex128), times),
        ),
    )


def b2_ftf_input(*, sampled: bool) -> Input:
    """Declare B2's 24-level common-bath witness with per-cavity Purcell.

    sampled=True chooses the aligned sampled pair; False chooses the single
    constant F2 control with matching peak F2 drive. Both start in the equal
    superposition of DC eigenstates 4 and 6 and cover one 413.995726 ns span.
    Each build transfers a fresh source to the caller, who must close it.
    Invalid model, envelope file and timeline errors propagate on build.
    """
    name = B2_FTF_SAMPLED if sampled else B2_FTF_CONSTANT
    families = ("dop853",) if sampled else ("t6",)
    waveform = "sampled pair" if sampled else "constant F2"
    route_targets = (*families, "multitone_gate" if sampled else "floquet_period")

    def build() -> Scene:
        with ExitStack() as stack:
            source = _source(
                _B2_FLUX_PHI0, _B2_RETENTION, superposition=_B2_COHERENT_STATES
            )
            stack.callback(source.close)
            batch = feature_batch(
                source, _b2_pulses(sampled=sampled), level=_DC, end_ns=_B2_DURATION_NS
            )
            stack.pop_all()
        return Scene(name, source, batch, families)

    return Input(
        name,
        build,
        f"B2 common-bath coherence witness, {waveform} with per-cavity Purcell",
        category="real",
        expected_routes={
            family: {family: (1, _B2_DURATION_NS)} for family in route_targets
        },
        manifest={
            "dc_flux_phi0": _B2_FLUX_PHI0,
            "retained_levels": _B2_RETENTION,
            "initial_equal_superposition": _B2_COHERENT_STATES,
            "witness_transitions": ((4, 1), (6, 3)),
            "purcell": "one bath channel per cavity",
            "envelope": waveform,
            "shot_ns": _B2_DURATION_NS,
            "phase_origin_ns": 0.0,
        },
    )


# ADR-0078 (Family retention) governs the following FTF advantage candidates.
def multitone_rwa_ftf_gaussian_scan_input() -> Input:
    """Declare 24 weak, resonant Gaussian pairs on distinct FTF charge ports.

    Points use the same envelope and DC Gibbs state for first_evolve. Each
    build returns a fresh caller-owned source; model/timing errors propagate.
    """
    shot_ns, sigma_ns, knots, point_count = 100.0, 25.0, 33, 24
    coupling_range_ghz = (0.00015, 0.0000375)
    tones = ((_F1, (0, 2), 2.39996322), (_F2, (0, 1), 2.39996322 + 1.113))
    families = ("multitone_rwa", "multitone_gate", "dop853")
    reason = (
        "multitone_rwa admits weak aligned 100 ns FTF Gaussians on distinct "
        "charge ports; 24 resonant shots share their envelope and starting density"
    )

    def build() -> Scene:
        times = np.linspace(0, shot_ns, knots)
        values = np.exp(-0.5 * ((times - shot_ns / 2) / sigma_ns) ** 2)
        envelope = EnvelopeSpec("sampled", values.astype(complex), times)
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
            for index, coupling in enumerate(
                np.linspace(*coupling_range_ghz, point_count)
            )
        )
        with ExitStack() as stack:
            source = _source(_NOMINAL_FLUX_PHI0, 32)
            stack.callback(source.close)
            batch = feature_batch(
                source,
                points[0],
                level=_DC,
                end_ns=shot_ns,
                additional_points=points[1:],
            )
            stack.pop_all()
        return Scene(MULTITONE_RWA_FTF_GAUSSIAN_SCAN, source, batch, families)

    return Input(
        MULTITONE_RWA_FTF_GAUSSIAN_SCAN,
        build,
        reason,
        category="real",
        expected_routes={
            family: {family: (point_count, point_count * shot_ns)}
            for family in families
        },
        manifest={
            "comparison_mode": "first_evolve",
            "dc_flux_phi0": _NOMINAL_FLUX_PHI0,
            "retained_levels": 32,
            "initial_density": "DC Gibbs",
            "purcell": "one bath channel per cavity",
            "pulse_sequence": reason,
            "shot_ns": shot_ns,
            "point_count": point_count,
            "detuning_ghz": 0.0,
            "coupling_range_ghz": coupling_range_ghz,
            "tones_port_transition_phase_step_rad": tones,
            "envelope": {"shape": "Gaussian", "sigma_ns": sigma_ns, "knots": knots},
        },
    )


def dyson_ftf_phase_sweep_input() -> Input:
    """Declare short resonant F1 plateaus on the 32-level DC Gibbs state."""
    shot_ns, point_count = 8.0, 24
    coupling_ghz, phase_step_rad = 0.00015, 2.39996322
    families = ("dyson", "floquet_period", "t6")
    reason = (
        "Dyson admits weak resonant 8 ns F1 plateaus on the 32-level FTF model; "
        "24 phase points share the starting density, and single-tone RWA is refused"
    )

    def build() -> Scene:
        envelope = EnvelopeSpec("constant")
        points = tuple(
            (
                FeaturePulse(
                    _F1,
                    (0, 2),
                    coupling_ghz,
                    0.0,
                    (point * phase_step_rad) % tau,
                    0.0,
                    shot_ns,
                    envelope,
                ),
            )
            for point in range(point_count)
        )
        with ExitStack() as stack:
            source = _source(_NOMINAL_FLUX_PHI0, 32)
            stack.callback(source.close)
            batch = feature_batch(
                source,
                points[0],
                level=_DC,
                end_ns=shot_ns,
                additional_points=points[1:],
            )
            stack.pop_all()
        return Scene(DYSON_FTF_PHASE_SWEEP, source, batch, families)

    return Input(
        DYSON_FTF_PHASE_SWEEP,
        build,
        reason,
        category="real",
        expected_routes={
            family: {family: (point_count, point_count * shot_ns)}
            for family in families
        },
        manifest={
            "comparison_mode": "first_evolve",
            "dc_flux_phi0": _NOMINAL_FLUX_PHI0,
            "retained_levels": 32,
            "initial_density": "DC Gibbs",
            "purcell": "one bath channel per cavity",
            "port": _F1,
            "transition": (0, 2),
            "envelope": "constant",
            "coupling_ghz": coupling_ghz,
            "detuning_ghz": 0.0,
            "shot_ns": shot_ns,
            "point_count": point_count,
            "phase_step_rad": phase_step_rad,
            "phase_origin_ns": 0.0,
        },
    )


def dyson_ftf_detuned_plateau_input() -> Input:
    """Declare one weak, red-detuned F1 plateau on the 32-level DC Gibbs state."""
    shot_ns, coupling_ghz, detuning_ghz = 32.0, 0.0005, -0.025
    families = ("dyson", "floquet_period", "t6")
    reason = (
        "Dyson admits a 32 ns FTF F1 plateau at 0.5 MHz and -25 MHz detuning; "
        "single-tone RWA is refused at this coordinate"
    )
    pulse = FeaturePulse(
        _F1,
        (0, 2),
        coupling_ghz,
        detuning_ghz,
        0.0,
        0.0,
        shot_ns,
        EnvelopeSpec("constant"),
    )

    def build() -> Scene:
        with ExitStack() as stack:
            source = _source(_NOMINAL_FLUX_PHI0, 32)
            stack.callback(source.close)
            batch = feature_batch(source, (pulse,), level=_DC, end_ns=shot_ns)
            stack.pop_all()
        return Scene(DYSON_FTF_DETUNED_PLATEAU, source, batch, families)

    return Input(
        DYSON_FTF_DETUNED_PLATEAU,
        build,
        reason,
        category="real",
        expected_routes={family: {family: (1, shot_ns)} for family in families},
        manifest={
            "comparison_mode": "first_evolve",
            "dc_flux_phi0": _NOMINAL_FLUX_PHI0,
            "retained_levels": 32,
            "initial_density": "DC Gibbs",
            "purcell": "one bath channel per cavity",
            "port": _F1,
            "transition": (0, 2),
            "envelope": "constant",
            "coupling_ghz": coupling_ghz,
            "detuning_ghz": detuning_ghz,
            "shot_ns": shot_ns,
            "phase_origin_ns": 0.0,
            "phase_rad": 0.0,
        },
    )


def dyson_ftf_low_power_spectrum_input() -> Input:
    """Declare two low-power F1 detuning sweeps for first_evolve.

    Each build returns 202 independent 1 µs plateaus on the 32-level FTF
    model with per-cavity Purcell loss. They share the DC Gibbs state and
    zero carrier phase at shot start. The caller closes the fresh source;
    model and timeline validation errors propagate on build.
    """
    shot_ns = 1000.0
    couplings_ghz = (0.0000035, 0.000007)
    detuning_scan = (-0.00075, 0.00075, 101)
    point_count = len(couplings_ghz) * detuning_scan[2]
    families = ("dyson", "floquet_period", "t6", "dop853")
    reason = (
        "Weak F1 probes scan both sides of resonance at two powers. All 202 "
        "plateaus pass Dyson admission at budget 1e-3 and share one DC start; "
        "single-tone RWA exceeds its retained dimension limit."
    )

    def build() -> Scene:
        envelope = EnvelopeSpec("constant")
        points = tuple(
            (
                FeaturePulse(
                    _F1, (0, 2), coupling, float(detuning), 0.0, 0.0, shot_ns, envelope
                ),
            )
            for coupling in couplings_ghz
            for detuning in np.linspace(*detuning_scan)
        )
        with ExitStack() as stack:
            source = _source(_NOMINAL_FLUX_PHI0, 32)
            stack.callback(source.close)
            batch = feature_batch(
                source,
                points[0],
                level=_DC,
                end_ns=shot_ns,
                additional_points=points[1:],
            )
            stack.pop_all()
        return Scene(DYSON_FTF_LOW_POWER_SPECTRUM, source, batch, families)

    return Input(
        DYSON_FTF_LOW_POWER_SPECTRUM,
        build,
        reason,
        category="real",
        expected_routes={
            family: {family: (point_count, point_count * shot_ns)}
            for family in families
        },
        manifest={
            "comparison_mode": "first_evolve",
            "dc_flux_phi0": _NOMINAL_FLUX_PHI0,
            "retained_levels": 32,
            "initial_density": "DC Gibbs",
            "purcell": "one bath channel per cavity",
            "port": _F1,
            "transition": (0, 2),
            "envelope": "constant",
            "couplings_ghz": couplings_ghz,
            "detuning_ghz_start_stop_count": detuning_scan,
            "shot_ns": shot_ns,
            "point_count": point_count,
            "phase_origin_ns": 0.0,
            "phase_rad": 0.0,
        },
    )


# Map scenario names to declarations without constructing the joint model.
FTF_FEATURE_BUILDERS = {
    FTF_MIXED_SHAPED: ftf_mixed_shaped_input,
    B2_FTF_CONSTANT: partial(b2_ftf_input, sampled=False),
    B2_FTF_SAMPLED: partial(b2_ftf_input, sampled=True),
    MULTITONE_RWA_FTF_GAUSSIAN_SCAN: multitone_rwa_ftf_gaussian_scan_input,
    DYSON_FTF_PHASE_SWEEP: dyson_ftf_phase_sweep_input,
    DYSON_FTF_DETUNED_PLATEAU: dyson_ftf_detuned_plateau_input,
    DYSON_FTF_LOW_POWER_SPECTRUM: dyson_ftf_low_power_spectrum_input,
}
