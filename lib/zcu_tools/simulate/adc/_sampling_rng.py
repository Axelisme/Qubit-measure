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


_WORD_BITS = 32
_WORD_MASK = (1 << _WORD_BITS) - 1


def sampling_rng(
    identity: SamplingIdentity, purpose: SamplingPurpose, *coordinates: int
) -> np.random.Generator:
    """Restart one purpose at nonnegative event or channel/read coordinates."""
    key = (int(purpose), *coordinates)
    if any(index > _WORD_MASK for index in coordinates):
        # Large channel IDs are valid. Length-prefix each index so its words
        # cannot be mistaken for another coordinate or a short key.
        words = []
        for index in coordinates:
            length = max(1, (index.bit_length() + _WORD_BITS - 1) // _WORD_BITS)
            words.append(length)
            words.extend(
                (index >> (_WORD_BITS * offset)) & _WORD_MASK
                for offset in range(length)
            )
        key = (int(purpose), *words)
    return np.random.Generator(
        np.random.PCG64(
            np.random.SeedSequence(
                entropy=(identity.seed, *identity.stream), spawn_key=key
            )
        )
    )
