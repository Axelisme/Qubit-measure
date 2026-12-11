"""Fixed feature scenes for the Purcell-on F1–coupler–F2 model."""

from contextlib import ExitStack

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
_DC = (0, 0, 0)
_NOMINAL_FLUX_PHI0 = (0.48, 0.20, 0.49)
_F1 = "f1_charge"
_F2 = "f2_charge"


def _source(dc_flux_phi0: tuple[float, float, float], retained: int) -> ModelSource:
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
    return model_source(
        joint, drive_sources(settings, joint), resonators=resonators(settings)
    )


def _mixed_pulses() -> tuple[FeaturePulse, ...]:
    times = np.linspace(0.0, 100.0, 33)
    center = times - 50.0
    gaussian = np.exp(-0.5 * (center / 25.0) ** 2)
    pair = EnvelopeSpec("sampled", gaussian.astype(complex), times)
    # The F1 DRAG quadrature uses the local anharmonicity in GHz.
    quadrature = center * gaussian / (25.0**2 * 4.855628336465323)
    quadrature[[0, -1]] = 0.0
    drag = EnvelopeSpec("sampled", gaussian + 1j * quadrature, times)
    turn = np.pi * times / 100.0
    sampled_values = np.sin(turn) ** 2 * (0.82 + 0.18 * np.cos(5.0 * turn))
    sampled_values[[0, -1]] = 0.0
    sampled = EnvelopeSpec("sampled", sampled_values.astype(complex), times)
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
