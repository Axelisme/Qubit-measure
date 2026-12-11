"""Fixed feature scenes for the Purcell-on F1–coupler–F2 model."""

from contextlib import ExitStack
from functools import partial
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
from tools.family_pareto_gate_scenes import representative_cz_envelope
from tools.family_pareto_inputs import Input, Scene
from tools.family_pareto_settings import FTF_MODEL

FTF_MIXED_SHAPED = "feature_ftf_mixed_shaped"
B2_FTF_CONSTANT = "b2-ftf-q2-constant"
B2_FTF_SAMPLED = "b2-ftf-overlap-sampled"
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


def _mixed_pulses() -> tuple[FeaturePulse, ...]:
    times = np.linspace(0.0, 100.0, 33)
    center = times - 50.0
    gaussian = np.exp(-0.5 * (center / 25.0) ** 2)
    pair = EnvelopeSpec("sampled", gaussian.astype(np.complex128), times)
    # The F1 DRAG quadrature uses the local anharmonicity in GHz.
    quadrature = center * gaussian / (25.0**2 * 4.855628336465323)
    quadrature[[0, -1]] = 0.0
    drag = EnvelopeSpec(
        "sampled", np.asarray(gaussian + 1j * quadrature, dtype=np.complex128), times
    )
    turn = np.pi * times / 100.0
    sampled_values = np.sin(turn) ** 2 * (0.82 + 0.18 * np.cos(5.0 * turn))
    sampled_values[[0, -1]] = 0.0
    sampled = EnvelopeSpec("sampled", sampled_values.astype(np.complex128), times)
    cz = representative_cz_envelope()
    # CZ coordinates preserve the historical equal-gain relative port weights.
    # The joint (3, 9) transition is the representative |101> → |201> edge.
    cz_f1_ghz, cz_f2_ghz = 0.003320163414403583, 0.000301886936432176
    return (
        FeaturePulse(_F1, (0, 2), 0.0025, 0.0, 0.0, 0.0, 100.0, pair),
        FeaturePulse(_F2, (0, 1), 0.0025, 0.0, 0.0, 0.0, 100.0, pair),
        FeaturePulse(_F1, (0, 2), 0.0025, 0.0, 0.0, 100.0, 100.0, drag),
        FeaturePulse(_F2, (0, 1), 0.0025, 0.0, 0.0, 200.0, 100.0, sampled),
        FeaturePulse(_F1, (3, 9), cz_f1_ghz, 0.0, 0.0, 300.0, 200.0, cz),
        FeaturePulse(_F2, (3, 9), cz_f2_ghz, 0.0, 0.0, 300.0, 200.0, cz),
    )


def ftf_mixed_shaped_input() -> Input:
    """Declare four contiguous FTF supports at fixed flux with per-cavity Purcell.

    From the 32-level DC Gibbs density, play the aligned Gaussian pair, F1
    DRAG tail, F2 sampled tail, and uncalibrated charge-line CZ representative.
    Each build transfers a fresh source to the caller, who must close it.
    Model and timeline validation errors propagate; no compilation or evolution runs.
    """
    shot_ns = 500.0
    families = ("multitone_gate", "dop853")

    def build() -> Scene:
        with ExitStack() as stack:
            source = _source(_NOMINAL_FLUX_PHI0, 32)
            stack.callback(source.close)
            batch = feature_batch(source, _mixed_pulses(), level=_DC, end_ns=shot_ns)
            stack.pop_all()
        return Scene(FTF_MIXED_SHAPED, source, batch, families)

    return Input(
        FTF_MIXED_SHAPED,
        build,
        "Purcell-on FTF aligned pair, two distinct tails and representative CZ",
        category="real",
        companions_by_target={"multitone_gate": ("dop853",)},
        expected_routes={
            "multitone_gate": {"multitone_gate": (2, 300.0), "dop853": (2, 200.0)},
            "dop853": {"dop853": (4, shot_ns)},
        },
        manifest={
            "dc_flux_phi0": _NOMINAL_FLUX_PHI0,
            "retained_levels": 32,
            "initial_density": "DC Gibbs",
            "purcell": "one bath channel per cavity",
            "pulse_sequence": "aligned Gaussian pair, F1 DRAG, F2 sampled, two-port representative CZ",
            "shot_ns": shot_ns,
            "phase_origin_ns": 0.0,
            "cz_calibrated": False,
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
    route_targets = (*families, "multitone_gate") if sampled else families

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


# Map scenario names to declarations without constructing the joint model.
FTF_FEATURE_BUILDERS = {
    FTF_MIXED_SHAPED: ftf_mixed_shaped_input,
    B2_FTF_CONSTANT: partial(b2_ftf_input, sampled=False),
    B2_FTF_SAMPLED: partial(b2_ftf_input, sampled=True),
}
