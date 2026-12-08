"""Flow-count sampling and category-conditioned sums for projection chains."""

import numpy as np
from numpy.typing import NDArray

from .histograms import HistogramBins, cumulative_count_bins
from .model import RealArray
from .projection import ProjectionChain


def chain_counts(
    chain: ProjectionChain,
    reps: int,
    rng: np.random.Generator,
    pair_events: frozenset[int],
) -> HistogramBins:
    """Keep incoming transition flows for selected events, occupancies otherwise."""
    counts = rng.multinomial(reps, chain.initial)
    histograms = [counts]
    for event, transition in enumerate(chain.transitions, start=1):
        following = np.zeros_like(counts)
        flows = []
        for source in range(counts.shape[-1]):
            row = rng.multinomial(counts[..., source], transition[..., source, :])
            following += row
            if event in pair_events:
                flows.append(row)
        histograms.append(np.concatenate(flows, axis=-1) if flows else following)
        counts = following
    return cumulative_count_bins(tuple(histograms))


def chain_conditional(
    values: RealArray,
    events: NDArray[np.int64],
    bins: HistogramBins,
    residual: RealArray | None,
) -> RealArray:
    """Select means on common bins, adding pair-conditioned carry where present.

    values is (*points, reads, states, 2), events is (*points, reads) in the
    same output-column order, and residual is (*points, reads, prev, next, 2)
    or None. Pair categories use C-order (prev, next).
    """
    categories = np.take_along_axis(
        np.stack(bins.indices, axis=-2), events[..., :, None], axis=-2
    )[..., None]
    means = np.take_along_axis(values, categories % values.shape[-2], axis=-2)
    if residual is not None:
        pairs = residual.reshape((*residual.shape[:-3], -1, 2))
        means += np.take_along_axis(pairs, categories, axis=-2)
    return means
