"""Observe ADC seed derivation without replacing NumPy draws."""

import numpy as np
import pytest


def observe_seeds(monkeypatch: pytest.MonkeyPatch) -> list[np.random.SeedSequence]:
    """Record seeds as NumPy constructs them; IQ does not expose the draw seeds."""
    seed_sequence = np.random.SeedSequence
    seen: list[np.random.SeedSequence] = []

    def record_seed_sequence(entropy=None, *args, **kwargs):
        sequence = seed_sequence(entropy, *args, **kwargs)
        seen.append(sequence)
        return sequence

    monkeypatch.setattr(np.random, "SeedSequence", record_seed_sequence)
    return seen
