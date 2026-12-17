"""Seed isolation across physical shots and compact statistics at the ADC seam."""

import numpy as np
from zcu_tools.simulate import adc
from zcu_tools.simulate.boundary import SamplingIdentity


def test_physical_and_statistics_purposes_do_not_reuse_seeds(monkeypatch):
    rates = np.array([[0.0, 0.025], [0.015, 0.0]])
    model = adc.ReadoutModel(
        "sampling-streams",
        ("g", "e"),
        np.array([[6.0], [6.04]]),
        6.0,
        np.array([0.04]),
        np.array([0.16]),
        rates,
        mismatch_phase_rad=np.zeros(1),
        receiver=adc.Receiver(noise_covariance=np.eye(2)),
    )
    events = tuple(
        adc.ReadoutEvent(
            (adc.ReadoutPulse(t, t + 20, 1.0, 6.0),),
            (adc.SampleGrid(t + np.array([10.0, 20.0]), 6.0),),
        )
        for t in (0.0, 30.0)
    )
    batch = adc.ReadoutBatch(model, (events,), np.array([0], dtype=np.int64))
    batches = {3: batch, 7: batch}
    mixture = adc.ProjectionReadout(
        np.array([[0.4, 0.6]]), (np.eye(2)[None], np.eye(2)[None])
    )
    chain = adc.ProjectionChain(
        np.array([[0.4, 0.6]]), rates, (np.array([30.0]),), (np.eye(2)[None],)
    )
    conditional = adc.ADC(model).responses(batch)
    channels = tuple(
        adc.ChannelReadout(channel, conditional, batch.content_index, model.receiver)
        for channel in batches
    )
    seed_sequence = np.random.SeedSequence
    seeds: list[tuple[int, ...]] = []

    def record_seed_sequence(entropy=None, *args, **kwargs):
        # Equality of generated IQ cannot prove that two purposes used different keys.
        sequence = seed_sequence(entropy, *args, **kwargs)
        seeds.append(tuple(sequence.generate_state(4).tolist()))
        return sequence

    monkeypatch.setattr(np.random, "SeedSequence", record_seed_sequence)
    for acquire, round_index in ((2, 3), (2, 4), (3, 3)):
        trace_identity = SamplingIdentity(37, (acquire, round_index, 0))
        raw_identity = SamplingIdentity(37, (acquire, round_index, 1))
        adc.sample_traces(mixture, batches, reps=8, identity=trace_identity)
        adc.PreparedRawShots(mixture, batches, reps=8).bind(raw_identity).materialize(
            8, 1
        )
        adc.round_statistics(
            chain,
            channels,
            reps=8,
            seed=37,
            acquire_sequence=acquire,
            round_index=round_index,
        )

    # Each shot path draws one outcome, two event starts, two event paths and
    # four ADC/read noises. Statistics draw two event counts and four noises.
    assert len(set(seeds)) == len(seeds) == 3 * (9 + 9 + 6)
