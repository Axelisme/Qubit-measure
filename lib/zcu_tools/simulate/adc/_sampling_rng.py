"""Derive call-local PCG64 streams for ADC sampling purposes."""

from enum import IntEnum

import numpy as np

from zcu_tools.simulate.boundary import SamplingIdentity


class SamplingPurpose(IntEnum):
    """First word of each ADC sampling key; each purpose owns its coordinates."""

    INITIAL_STATE = 0
    JUMP_PATH = 1
    SHOT_NOISE = 2
    EVENT_COUNTS = 3
    STATISTICS_NOISE = 4
    MIXTURE_OUTCOME = 5


def sampling_rng(
    identity: SamplingIdentity, purpose: SamplingPurpose, *coordinates: int
) -> np.random.Generator:
    """Restart one purpose at nonnegative event or channel/read coordinates.

    SeedSequence uses the root seed and identity stream as entropy, and the
    purpose followed by the coordinates as its spawn key. Coordinates are
    intended to fit in 32 bits. Distinct keys do not guarantee disjoint streams.
    """
    return np.random.Generator(
        np.random.PCG64(
            np.random.SeedSequence(
                entropy=(identity.seed, *identity.stream),
                spawn_key=(int(purpose), *coordinates),
            )
        )
    )
