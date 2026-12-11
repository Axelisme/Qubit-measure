"""Physical feature inputs produce absolute-time evolution tracks."""

from contextlib import closing

import numpy as np
from zcu_tools.simulate.evolution import (
    EnvelopeSpec,
    ModelSource,
    SecularDrive,
    SecularModel,
    segment_spans,
)

from tools.family_pareto_features import FeaturePulse, feature_batch


def test_physical_pulses_set_matrix_element_detuning_phase_and_idle_support() -> None:
    # E2-E1 = 1.25 GHz; its exp(-iθ) coefficient per gain is (0.6+0.2)/2.
    x = np.zeros((3, 3), dtype=complex)
    y = np.zeros_like(x)
    x[2, 1] = x[1, 2] = 0.6
    y[2, 1], y[1, 2] = -0.2j, 0.2j
    model = SecularModel(
        (3,),
        "physical-feature-fixture",
        np.array([0.0, 0.5, 1.75]),
        np.eye(3, dtype=complex),
        (SecularDrive("charge", x, y),),
        np.zeros((3, 3)),
        np.zeros((3, 3)),
    )
    shaped = EnvelopeSpec("sampled", np.array([0, 1, 0], complex), np.array([0, 2, 4]))
    constant = EnvelopeSpec("constant")
    pulses = (
        FeaturePulse("charge", (1, 2), 0.1, -0.125, 0.3, 0.0, 4.0, shaped),
        FeaturePulse("charge", (1, 2), 0.2, 0.25, -0.8, 7.0, 3.0, constant),
    )
    with closing(
        ModelSource(
            np.diag(np.full(3, 1 / 3, dtype=np.complex128)), lambda level: model
        )
    ) as source:
        batch = feature_batch(source, pulses, level=(3,), end_ns=12.0)

    first, second = batch.tracks
    np.testing.assert_allclose([first.amplitude[0], second.amplitude[0]], [0.25, 0.5])
    np.testing.assert_array_equal(
        [first.frequency_ghz[0], second.frequency_ghz[0]], [1.125, 1.5]
    )
    np.testing.assert_array_equal(
        [first.phase_rad[0], second.phase_rad[0]], [0.3, -0.8]
    )
    assert first.envelopes[first.envelope_index[0]].identity == shaped.identity
    assert second.envelopes[second.envelope_index[0]].identity == constant.identity
    np.testing.assert_array_equal(batch.flux.level, [[3]])
    assert tuple(segment_spans(batch)[0]) == ((0, 4), (4, 7), (7, 10), (10, 12))
