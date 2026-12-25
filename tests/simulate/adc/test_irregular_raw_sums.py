"""Integrated raw on irregular grids with state transitions."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from zcu_tools.simulate import adc
from zcu_tools.simulate.boundary import SamplingIdentity

from tests.simulate.adc._integrated import model


def test_irregular_raw_ignores_overflow_in_unobserved_tail() -> None:
    # The intermediate state resonates with the dense late samples, but the
    # shots have already left it. Only the extrapolated tails overflow.
    times = np.r_[np.linspace(2.01, 10, 200), np.linspace(30, 35, 2000), 200.0]
    grid = adc.SampleGrid(times, 7.0)
    readout = adc.ProjectionReadout.unprojected(np.array([0.0, 0.0, 1.0]))

    def observed(amplitude: float):
        readout_model = adc.ReadoutModel(
            "tail",
            ("g", "e", "f"),
            np.array([[6.0], [7.0], [6.0]]),
            6.0,
            np.array([0.01]),
            np.array([0.1]),
            np.array([[0, 0.5, 0], [0, 0, 0.4], [0, 0, 0]]),
            mismatch_phase_rad=np.zeros(1),
            receiver=adc.Receiver(gain=100 / amplitude),
        )
        pulse = adc.ReadoutPulse(0.0, 2.0, amplitude, 6.0)
        event = adc.ReadoutEvent((pulse,), (grid,))
        content = adc.ReadoutBatch(readout_model, ((event,),), np.array([0]))
        shots = adc.PreparedRawShots(readout, {0: content}, reps=256)
        return shots.bind(SamplingIdentity(52)).materialize(256, 0)[0]

    assert_array_equal(observed(1e307), observed(1.0))


def _irregular_batch(
    cavities: int, *, mux: bool, long_window: bool
) -> adc.ReadoutBatch:
    rates = np.array([[0, 0.09, 0], [0, 0, 0.15], [0, 0, 0]])
    line = model(rates, receiver=adc.Receiver(gain=10_000, phase_rad=0.4))
    readout_model = replace(
        line,
        frequencies_ghz=line.frequencies_ghz[:, :cavities],
        kappa_internal_per_ns=line.kappa_internal_per_ns[:cavities],
        kappa_external_per_ns=np.array([0.045, 0.03])[:cavities],
        mismatch_phase_rad=np.array([0.2, -0.3])[:cavities],
    )
    pulses = (adc.ReadoutPulse(0, 48, 0.8 + 0.2j, 6.007),)
    if mux:
        pulses += (adc.ReadoutPulse(5, 39, 0.3 - 0.4j, 6.023),)
    times = np.array([-2, 1, 9, 14, 22, 27, 36, 49, 57.0])
    if long_window:
        # Dense during the cascade, followed by a long dissipative tail.
        times = np.r_[np.linspace(-2, 55, 96), np.linspace(60, 640, 19)]
    grid = adc.SampleGrid(times, 6.003)
    return adc.ReadoutBatch(
        readout_model, ((adc.ReadoutEvent(pulses, (grid,)),),), np.array([0])
    )


@pytest.mark.parametrize("cavities", [1, 2])
def test_irregular_raw_rounding_after_jumps(cavities, monkeypatch):
    from zcu_tools.simulate.adc import raw

    # Materialize exposes only integers. Observe the input to the real rounding seam.
    layout = raw.shot_layout
    unrounded = []

    def observe(values, *args):
        unrounded.append(values[0].copy())
        return layout(values, *args)

    monkeypatch.setattr(raw, "shot_layout", observe)
    content = _irregular_batch(cavities, mux=False, long_window=True)
    readout = adc.ProjectionReadout.unprojected(np.array([0.0, 0.0, 1.0]))
    identity = SamplingIdentity(52)
    reps = 64

    def traces(batch):
        return (
            adc.sample_traces(readout, {0: batch}, reps=reps, identity=identity)
            .channels[0]
            .iq
        )

    samples = traces(content)
    center = samples[0, 0].sum(axis=0)
    boundary = np.floor(center) + 0.5
    for delta in (-1e-7, -1e-10, 0.0, 1e-10, 1e-7):
        receiver = replace(
            content.model.receiver,
            offset=(boundary + delta - center) / samples.shape[-2],
        )
        shifted = replace(content, model=replace(content.model, receiver=receiver))
        expected = traces(shifted).sum(axis=-2)
        prepared = adc.PreparedRawShots(readout, {0: shifted}, reps=reps)
        actual = prepared.bind(identity).materialize(reps, 0)[0]
        integrated = unrounded.pop()
        assert_allclose(expected[0, 0], boundary + delta, rtol=0, atol=1e-8)
        assert_allclose(integrated, expected, rtol=0, atol=1e-8)
        assert_array_equal(actual, np.rint(integrated))
        # A different integer is legal only if the two sums straddle the tie.
        rounded = np.rint(expected)
        changed = actual != rounded
        assert_array_equal(np.abs(actual - rounded)[changed], 1)
        tie = (actual + rounded) / 2
        assert np.all(((integrated - tie) * (expected - tie))[changed] <= 0)


@pytest.mark.parametrize("mux", [False, True], ids=["single-tone", "overlapping-tones"])
@pytest.mark.parametrize("long_window", [False, True])
def test_irregular_raw_sums_match_same_multijump_traces(
    mux: bool, long_window: bool
) -> None:
    content = _irregular_batch(2, mux=mux, long_window=long_window)
    readout = adc.ProjectionReadout.unprojected(np.array([0.0, 0.0, 1.0]))
    batches = {0: content}
    reps = 64
    identity = SamplingIdentity(52)
    prepared = adc.PreparedRawShots(readout, batches, reps=reps)
    owner = adc.RawPlanOwner()
    traces = adc.sample_traces(readout, batches, reps=reps, identity=identity)
    expected = np.rint(traces.channels[0].iq.sum(axis=-2))
    raw = owner.bind(prepared, identity).materialize(reps, 0)[0]
    assert np.unique(expected[:, 0], axis=0).shape[0] > reps // 2
    assert raw.dtype == np.int64
    assert_array_equal(raw, expected)
    assert_array_equal(owner.bind(prepared, identity).materialize(reps, 0)[0], raw)
    owner.retire()
    assert_array_equal(prepared.bind(identity).materialize(reps, 0)[0], raw)
