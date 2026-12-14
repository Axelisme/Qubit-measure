"""Fixed feature scenes for the Purcell-on F1–coupler–F2 model."""

from contextlib import ExitStack
from functools import partial
from math import tau
from pathlib import Path

import numpy as np
from zcu_tools.simulate.evolution import EnvelopeSpec, FluxWaveform, ModelSource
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
B3_FTF_RAMP = "b3-ftf-flux-ramp"
B3_FTF_DRIVEN = "b3-ftf-driven-flux"
B4_FTF_LONG_GAUSSIAN = "b4-ftf-long-gaussian"
B4_FTF_SAME_PORT_TONES = "b4-ftf-same-port-tones"
B5_FTF_GAUSSIAN_TRAIN = "b5-ftf-gaussian-train"
B5_FTF_SHORT_GAUSSIANS = "b5-ftf-short-gaussians"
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
_B4_DURATION_NS = 512.0
_B5_DURATION_NS = 512.0
_B2_ENVELOPES = (
    Path(__file__).resolve().parent / "data/family_pareto/b2-sampled-envelopes.csv.gz"
)


def _source(
    dc_flux_phi0: tuple[float, float, float],
    retained: int,
    *,
    superposition: tuple[int, int] | None = None,
    include_flux_expansion: bool = False,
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
        joint.flux_expansion() if include_flux_expansion else None,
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
    families = ("dyson", "floquet_period", "t6")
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


def b3_ftf_flux_input(*, driven: bool) -> Input:
    """Declare one weak continuous coupler excursion with a common-bath witness.

    driven=True adds a detuned constant F2 tone for the full 192 ns shot;
    False selects a 256 ns undriven ramp. Each starts from the same coherent
    FTF operating point as the fixed-flux bath witness. Each build supplies a
    fresh source that the caller must close. Model and timeline errors propagate.
    """
    name = B3_FTF_DRIVEN if driven else B3_FTF_RAMP
    family = "flux_dop853" if driven else "adiabatic_map"
    shot_ns = 192.0 if driven else 256.0
    # Use a small tail-scale excursion to isolate bath transfer from nonadiabatic motion.
    excursion_phi0 = 5e-5
    fraction = np.linspace(0.0, 1.0, 9)
    times = fraction * shot_ns
    flux = np.tile(_B2_FLUX_PHI0, (len(times), 1))
    flux[:, 1] += excursion_phi0 * fraction**2 * (3.0 - 2.0 * fraction)
    waveform = FluxWaveform(np.array([0, len(times)]), times, flux)
    drive = (
        FeaturePulse(
            _F2, (0, 1), 0.0006, -0.005, 0.0, 0.0, shot_ns, EnvelopeSpec("constant")
        )
        if driven
        else None
    )

    def build() -> Scene:
        with ExitStack() as stack:
            source = _source(
                _B2_FLUX_PHI0,
                _B2_RETENTION,
                superposition=_B2_COHERENT_STATES,
                include_flux_expansion=True,
            )
            stack.callback(source.close)
            batch = feature_batch(
                source,
                (drive,) if drive is not None else (),
                level=_DC,
                end_ns=shot_ns,
                flux_waveform=waveform,
            )
            stack.pop_all()
        return Scene(name, source, batch, (family,))

    return Input(
        name,
        build,
        "Continuous coupler flux with common-bath coherence transfer",
        category="real",
        expected_routes={family: {family: (1, shot_ns)}},
        manifest={
            "dc_flux_phi0": _B2_FLUX_PHI0,
            "retained_levels": _B2_RETENTION,
            "initial_equal_superposition": _B2_COHERENT_STATES,
            "witness_transitions": ((4, 1), (6, 3)),
            "purcell": "one bath channel per cavity",
            "bath_level": _DC,
            "coupler_excursion_phi0": excursion_phi0,
            "flux_shape": "nine uniform samples of cubic smoothstep, linear interpolation",
            "shot_ns": shot_ns,
            "f2_tone": {
                "transition": drive.transition,
                "coupling_ghz": drive.coupling_ghz,
                "detuning_ghz": drive.detuning_ghz,
                "phase_rad": drive.phase_rad,
                "envelope": drive.envelope.kind,
            }
            if drive is not None
            else None,
        },
    )


def _b5_f2_pulse(
    envelope: EnvelopeSpec, *, coupling_ghz: float, phase_rad: float = 0.0
) -> FeaturePulse:
    return FeaturePulse(
        _F2, (0, 1), coupling_ghz, 0.0, phase_rad, 0.0, _B5_DURATION_NS, envelope
    )


def _b5_ftf_shaped_input(
    name: str,
    family: str,
    pulses: tuple[FeaturePulse, ...],
    envelope: dict[str, object],
) -> Input:
    def build() -> Scene:
        with ExitStack() as stack:
            source = _source(
                _B2_FLUX_PHI0, _B2_RETENTION, superposition=_B2_COHERENT_STATES
            )
            stack.callback(source.close)
            batch = feature_batch(
                source,
                (pulses[0],),
                level=_DC,
                end_ns=_B5_DURATION_NS,
                additional_points=tuple((pulse,) for pulse in pulses[1:]),
            )
            stack.pop_all()
        return Scene(name, source, batch, (family,))

    return Input(
        name,
        build,
        f"Single-segment F2 shaping with common-bath coherence transfer for {family}",
        category="real",
        expected_routes={
            family: {family: (len(pulses), len(pulses) * _B5_DURATION_NS)}
        },
        manifest={
            "dc_flux_phi0": _B2_FLUX_PHI0,
            "retained_levels": _B2_RETENTION,
            "initial_equal_superposition": _B2_COHERENT_STATES,
            "witness_transitions": ((4, 1), (6, 3)),
            "purcell": "one bath channel per cavity",
            "bath_level": _DC,
            "port": _F2,
            "transition": (0, 1),
            "coupling_ghz": pulses[0].coupling_ghz,
            "detuning_ghz": 0.0,
            "phase_origin_ns": 0.0,
            "phases_rad": tuple(pulse.phase_rad for pulse in pulses),
            "shot_ns": _B5_DURATION_NS,
            "envelope": envelope,
        },
    )


def b5_ftf_gaussian_train_input() -> Input:
    """Declare one F2 Gaussian train on B2's fixed-flux common-bath model.

    The four lobes share one sampled envelope and one carrier. The build
    returns a fresh source the caller must close. Model and timeline errors
    propagate.
    """
    centers_ns = (64.0, 192.0, 320.0, 448.0)
    sigma_ns = 24.0
    times_ns = np.linspace(0.0, _B5_DURATION_NS, 129)
    offsets = times_ns[:, None] - np.asarray(centers_ns)
    values = np.exp(-0.5 * (offsets / sigma_ns) ** 2).sum(axis=1)
    pulse = _b5_f2_pulse(
        EnvelopeSpec("sampled", values.astype(complex), times_ns), coupling_ghz=0.00015
    )
    return _b5_ftf_shaped_input(
        B5_FTF_GAUSSIAN_TRAIN,
        "shaped_sambe",
        (pulse,),
        {"shape": "Gaussian train", "centers_ns": centers_ns, "sigma_ns": sigma_ns},
    )


def b5_ftf_short_gaussians_input() -> Input:
    """Declare three short F2 Gaussians sharing one period-table gain band.

    Each shot tapers from the Gaussian tails to zero at the shot edges, so
    one shaped segment spans the full bath witness. Width and phase vary. The build
    returns a fresh source the caller must close. Model and timeline errors
    propagate.
    """
    center_ns = _B5_DURATION_NS / 2
    offsets_ns = np.arange(-24.0, 25.0)
    # Taper the Gaussian tails without constant spans that split the shot.
    times_ns = np.concatenate(([0.0], center_ns + offsets_ns, [_B5_DURATION_NS]))
    sigmas_ns = (4.0, 5.0, 6.0)
    pulses = []
    for index, sigma_ns in enumerate(sigmas_ns):
        gaussian = np.exp(-0.5 * (offsets_ns / sigma_ns) ** 2)
        values = np.concatenate(([0j], gaussian.astype(complex), [0j]))
        pulses.append(
            _b5_f2_pulse(
                EnvelopeSpec("sampled", values, times_ns),
                coupling_ghz=0.000075,
                phase_rad=index * 2.39996322,
            )
        )
    return _b5_ftf_shaped_input(
        B5_FTF_SHORT_GAUSSIANS,
        "period_table",
        tuple(pulses),
        {
            "shape": "short Gaussian with tapered tails",
            "center_ns": center_ns,
            "sigmas_ns": sigmas_ns,
        },
    )


def _b4_ftf_input(
    name: str,
    family: str,
    pulses: tuple[FeaturePulse, ...],
    envelope: dict[str, object],
) -> Input:
    def build() -> Scene:
        with ExitStack() as stack:
            source = _source(
                _B2_FLUX_PHI0, _B2_RETENTION, superposition=_B2_COHERENT_STATES
            )
            stack.callback(source.close)
            batch = feature_batch(source, pulses, level=_DC, end_ns=_B4_DURATION_NS)
            stack.pop_all()
        return Scene(name, source, batch, (family,))

    return Input(
        name,
        build,
        f"Single-segment F2 common-bath coherence transfer for {family}",
        category="real",
        expected_routes={family: {family: (1, _B4_DURATION_NS)}},
        manifest={
            "dc_flux_phi0": _B2_FLUX_PHI0,
            "retained_levels": _B2_RETENTION,
            "initial_equal_superposition": _B2_COHERENT_STATES,
            "witness_transitions": ((4, 1), (6, 3)),
            "purcell": "one bath channel per cavity",
            "bath_level": _DC,
            "port": _F2,
            "transition": (0, 1),
            "couplings_ghz": tuple(pulse.coupling_ghz for pulse in pulses),
            "detunings_ghz": tuple(pulse.detuning_ghz for pulse in pulses),
            "phase_origin_ns": 0.0,
            "phases_rad": tuple(pulse.phase_rad for pulse in pulses),
            "shot_ns": _B4_DURATION_NS,
            "envelope": envelope,
        },
    )


def b4_ftf_long_gaussian_input() -> Input:
    """Declare one resonant F2 Gaussian on B2's fixed-flux common-bath model.

    The pulse spans four sigma and has a nonzero phase at shot t=0. Build
    returns a fresh source the caller must close. Model and timeline errors
    propagate.
    """
    sigma_ns, knots = 128.0, 33
    times_ns = np.linspace(0.0, _B4_DURATION_NS, knots)
    values = np.exp(-0.5 * ((times_ns - _B4_DURATION_NS / 2) / sigma_ns) ** 2)
    pulse = FeaturePulse(
        _F2,
        (0, 1),
        0.00005,
        0.0,
        0.7,
        0.0,
        _B4_DURATION_NS,
        EnvelopeSpec("sampled", values.astype(complex), times_ns),
    )
    return _b4_ftf_input(
        B4_FTF_LONG_GAUSSIAN,
        "single_tone_gate",
        (pulse,),
        {"shape": "Gaussian", "sigma_ns": sigma_ns, "knots": knots},
    )


def b4_ftf_same_port_tones_input() -> Input:
    """Declare two constant F2 tones on B2's fixed-flux common-bath model.

    One tone is resonant and the other is detuned by +50 MHz. Both span the
    shot and have nonzero shot-origin phases. Build returns a fresh source
    the caller must close. Model and timeline errors propagate.
    """
    envelope = EnvelopeSpec("constant")
    pulses = (
        FeaturePulse(_F2, (0, 1), 0.00005, 0.0, 0.7, 0.0, _B4_DURATION_NS, envelope),
        FeaturePulse(_F2, (0, 1), 0.000005, 0.05, 1.2, 0.0, _B4_DURATION_NS, envelope),
    )
    return _b4_ftf_input(
        B4_FTF_SAME_PORT_TONES,
        "common_frame",
        pulses,
        {"shape": "constant"},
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
    B3_FTF_RAMP: partial(b3_ftf_flux_input, driven=False),
    B3_FTF_DRIVEN: partial(b3_ftf_flux_input, driven=True),
    B5_FTF_GAUSSIAN_TRAIN: b5_ftf_gaussian_train_input,
    B5_FTF_SHORT_GAUSSIANS: b5_ftf_short_gaussians_input,
    B4_FTF_LONG_GAUSSIAN: b4_ftf_long_gaussian_input,
    B4_FTF_SAME_PORT_TONES: b4_ftf_same_port_tones_input,
}
