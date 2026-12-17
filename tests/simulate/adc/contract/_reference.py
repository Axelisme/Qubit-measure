"""Small test-only sampler validating that the reusable contract is satisfiable."""

from __future__ import annotations

import numpy as np
from zcu_tools.simulate import adc
from zcu_tools.simulate.boundary import (
    ChannelStatistics,
    RoundStatistics,
    SamplingIdentity,
)


def reference_statistics(
    readout: adc.ProjectionReadout,
    channels: tuple[adc.ChannelReadout, ...],
    *,
    reps: int,
    seed: int,
    acquire_sequence: int,
    round_index: int,
) -> RoundStatistics:
    """Draw a one-event mixture with shared counts and per-ADC/read noise."""
    populations = readout.populations[0][..., 0, :]

    def generator(*key: int) -> np.random.Generator:
        sequence = np.random.SeedSequence(
            [seed, acquire_sequence, round_index, 0], spawn_key=key
        )
        return np.random.Generator(np.random.PCG64(sequence))

    rng = generator(0)
    counts = np.array(
        [
            rng.multinomial(reps, p)
            for p in populations.reshape(-1, populations.shape[-1])
        ],
        dtype=np.int64,
    ).reshape(populations.shape)
    output = []
    for channel in channels:
        conditional = channel.conditional.sums[channel.content_index]
        covariance = (
            int(channel.conditional.sample_counts[0])
            * channel.receiver.noise_covariance
        )
        means = np.einsum("...s,...rsi->...ri", counts, conditional)
        noise = np.stack(
            [
                generator(1, channel.channel, read).multivariate_normal(
                    np.zeros(2),
                    reps * (covariance + np.eye(2) / 12),
                    size=means.shape[:-2],
                )
                for read in range(means.shape[-2])
            ],
            axis=-2,
        )
        order = channel.conditional.column_order[channel.content_index]
        output.append(
            ChannelStatistics(
                channel.channel,
                np.take_along_axis(means + noise, order[..., None], axis=-2),
                np.take_along_axis(conditional, order[..., None, None], axis=-3),
                covariance,
            )
        )
    return RoundStatistics(
        counts,
        tuple(output),
        SamplingIdentity(seed, (acquire_sequence, round_index, 1)),
    )
