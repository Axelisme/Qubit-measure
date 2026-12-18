"""Noiseless shot pairing across projected ADC read windows."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from zcu_tools.simulate import adc
from zcu_tools.simulate.boundary import SamplingIdentity


@pytest.mark.parametrize("mode", ["raw", "decimated"])
def test_next_read_starts_from_the_same_shots_terminal_path_state(mode):
    # Only g can jump, and it can only jump to e. The control maps these
    # endpoints to distinct absorbing states so the second read tags its start.
    rates = np.zeros((4, 4))
    rates[1, 0] = 0.025
    model = adc.ReadoutModel(
        "jump-carry",
        ("g", "e", "f", "h"),
        np.array([[6.0], [6.04], [5.97], [6.08]]),
        6.0,
        np.array([0.04]),
        np.array([0.16]),
        rates,
        mismatch_phase_rad=np.zeros(1),
        receiver=adc.Receiver(gain=1e8),
    )
    events = tuple(
        adc.ReadoutEvent(
            (adc.ReadoutPulse(start, start + 50, 1.0, 6.0),),
            (adc.SampleGrid(start + np.array([10.0, 20.0, 30.0, 40.0]), 6.0),),
        )
        for start in (0.0, 40.0)
    )
    batch = adc.ReadoutBatch(model, (events,), np.array([0], dtype=np.int64))
    initial = np.array([[1.0, 0.0, 0.0, 0.0]])
    departure = np.eye(4)[None, [2, 3, 0, 1]]
    survival = np.exp(-1)
    transition = departure.copy()
    transition[0, 0] = [0, 0, survival, 1 - survival]
    chain = adc.ProjectionChain(initial, rates, (np.array([40.0]),), (departure,))
    np.testing.assert_allclose(chain.transitions[0], transition, atol=1e-15)
    independent = adc.ProjectionChain(initial, rates, (np.zeros(1),), (transition,))
    identity = SamplingIdentity(17, (0, 0, 1))
    expected = [
        adc.ADC(replace(model, rates_per_ns=np.zeros_like(rates)))
        .response(event.pulses, event.grids[0])
        .traces
        for event in events
    ]
    reps = 128

    def sample(projected, content=batch):
        if mode == "raw":
            return (
                adc.PreparedRawShots(projected, {3: content}, reps=reps)
                .bind(identity)
                .materialize(reps, 0)[3][:, 0]
            )
        return (
            adc.sample_traces(projected, {3: content}, reps=reps, identity=identity)
            .channels[0]
            .iq
        )

    actual = sample(chain)
    assert_array_equal(actual[:, 0], sample(independent)[:, 0])
    if mode == "raw":
        expected = [np.rint(traces.sum(axis=-2)) for traces in expected]

    axes = tuple(range(1, actual[:, 0].ndim))
    stayed_ground = np.all(
        np.isclose(actual[:, 0], expected[0][0], rtol=0, atol=1e-3), axis=axes
    )
    assert 0 < stayed_ground.sum() < reps
    starts_in_f = np.all(
        np.isclose(actual[:, 1], expected[1][2], rtol=0, atol=1), axis=axes
    )
    starts_in_h = np.all(
        np.isclose(actual[:, 1], expected[1][3], rtol=0, atol=1), axis=axes
    )
    assert_array_equal(starts_in_f, stayed_ground)
    assert_array_equal(starts_in_h, ~stayed_ground)

    noisy = replace(
        batch,
        model=replace(
            model,
            receiver=replace(model.receiver, noise_covariance=np.eye(2) * 25),
        ),
    )
    # With no control, the continuation changes which shots can jump in the
    # second window. Even then the first read must keep its receiver noise.
    carry = adc.ProjectionChain(initial, rates, chain.free_ns, (np.eye(4)[None],))
    reset = adc.ProjectionChain(initial, rates, independent.free_ns, carry.departures)
    with_noise = sample(carry, noisy)
    assert_array_equal(with_noise[:, 0], sample(reset, noisy)[:, 0])
    assert_array_equal(with_noise, sample(carry, noisy))

    # Zero gain silences the field without changing the paths that are drawn.
    # This exposes the same receiver noise even in the changed second read.
    noise_only = replace(
        noisy,
        model=replace(noisy.model, receiver=replace(noisy.model.receiver, gain=0)),
    )
    assert_array_equal(sample(carry, noise_only), sample(reset, noise_only))
