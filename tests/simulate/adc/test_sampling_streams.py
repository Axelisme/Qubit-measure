"""Observe stream isolation through ADC trace, raw and compact outputs."""

from itertools import combinations

import numpy as np
import pytest
from zcu_tools.simulate import adc
from zcu_tools.simulate.boundary import SamplingIdentity


def test_receiver_streams_differ_by_adc_read_round_acquire_and_purpose():
    points = 64
    receiver = adc.Receiver(noise_covariance=np.eye(2))
    model = adc.ReadoutModel(
        "noise-streams",
        ("g",),
        np.array([[6.0]]),
        6.0,
        np.array([0.04]),
        np.array([0.16]),
        np.zeros((1, 1)),
        mismatch_phase_rad=np.zeros(1),
        receiver=receiver,
    )
    events = tuple(
        adc.ReadoutEvent((), (adc.SampleGrid(np.array([t]), 6.0),))
        for t in (10.0, 40.0)
    )
    batch = adc.ReadoutBatch(model, (events,), np.zeros(points, dtype=np.int64))
    batches = {3: batch, 7: batch}
    readout = adc.ProjectionChain(
        np.ones((points, 1)),
        model.rates_per_ns,
        (np.full(points, 30.0),),
        (np.ones((points, 1, 1)),),
    )
    conditional = adc.ADC(model).responses(batch)
    channels = tuple(
        adc.ChannelReadout(channel, conditional, batch.content_index, receiver)
        for channel in batches
    )
    prepared = adc.PreparedRawShots(readout, batches, reps=1)
    trace_noise = []
    compact_noise = []
    raw_noise = []
    for acquire, round_index in ((2, 3), (2, 4), (3, 3)):
        identity = SamplingIdentity(37, (acquire, round_index, 0))
        trace = adc.sample_traces(readout, batches, reps=1, identity=identity)
        compact = adc.round_statistics(
            readout,
            channels,
            reps=1,
            seed=37,
            acquire_sequence=acquire,
            round_index=round_index,
        )
        raw = prepared.bind(compact.raw_identity).materialize(1, 1)
        for signal in trace.channels:
            trace_noise.extend(signal.iq[:, read, 0, :] for read in range(2))
            raw_noise.extend(raw[signal.channel][:, 0, read, :] for read in range(2))
        for channel in compact.channels:
            # One shot, one sample, no pulse: remove only the rounding variance.
            compact_noise.extend(
                channel.sums[:, read, :] / np.sqrt(1 + 1 / 12) for read in range(2)
            )

    for left, right in combinations(trace_noise + compact_noise, 2):
        assert not np.allclose(left, right, rtol=0, atol=1e-12)
    rounded_trace_noise = [np.rint(noise) for noise in trace_noise]
    for left, right in combinations(raw_noise + rounded_trace_noise, 2):
        assert not np.array_equal(left, right)


@pytest.mark.parametrize("stochastic", ["initial state", "jump path"])
def test_equal_physical_reads_draw_separate_shot_realizations(stochastic):
    rates = np.array([[0.0, 0.025], [0.025, 0.0]])
    jumping = stochastic == "jump path"
    model = adc.ReadoutModel(
        "physical-streams",
        ("g", "e"),
        np.array([[6.0], [6.04]]),
        6.0,
        np.array([0.04]),
        np.array([0.16]),
        rates if jumping else np.zeros_like(rates),
        mismatch_phase_rad=np.zeros(1),
    )
    events = tuple(
        adc.ReadoutEvent(
            (adc.ReadoutPulse(t, t + 20, 1.0, 6.0),),
            (adc.SampleGrid(t + np.array([10.0, 20.0]), 6.0),),
        )
        for t in (0.0, 30.0)
    )
    batch = adc.ReadoutBatch(model, (events,), np.array([0], dtype=np.int64))
    populations = np.array([[[0.0, 1.0] if jumping else [0.5, 0.5]]])
    readout = adc.ProjectionReadout(np.ones((1, 1)), (populations, populations))
    signals = adc.sample_traces(
        readout, {3: batch}, reps=64, identity=SamplingIdentity(37)
    )
    iq = signals.channels[0].iq
    # Same pulse, grid, and population; only the selected sampling use varies.
    assert not np.allclose(iq[:, 0], iq[:, 1], rtol=0, atol=1e-10)

    if not jumping:
        # A fair draw between deterministic outcomes produces the same I/Q
        # distribution as drawing the initial state directly, not the same shots.
        outcome_states = np.eye(2)[None]
        mixture = adc.ProjectionReadout(
            np.array([[0.5, 0.5]]), (outcome_states, outcome_states)
        )
        mixed = adc.sample_traces(
            mixture, {3: batch}, reps=64, identity=SamplingIdentity(37)
        )
        assert not np.allclose(iq[:, 0], mixed.channels[0].iq[:, 0], rtol=0, atol=1e-10)
