"""Flow-count sampling and category-conditioned sums for projection chains."""

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulate.boundary import SamplingIdentity

from ._sampling_rng import SamplingPurpose, sampling_rng
from .histograms import HistogramBins, cumulative_count_bins
from .model import RealArray
from .projection import ProjectionChain


def chain_counts(
    chain: ProjectionChain, reps: int, identity: SamplingIdentity
) -> HistogramBins:
    """Draw occupancy histograms with one count stream per event, not per shot."""
    rng = sampling_rng(identity, SamplingPurpose.EVENT_COUNTS, 0)
    counts = rng.multinomial(reps, chain.initial)
    histograms = [counts]
    for event, transition in enumerate(chain.transitions, start=1):
        rng = sampling_rng(identity, SamplingPurpose.EVENT_COUNTS, event)
        # Preserve source-major, then C-order point draws. Limit the reordered
        # probabilities and sampled flows to 1 MiB each or one source row.
        tile = max(1, (1 << 20) // max(1, counts.nbytes))
        source_counts = np.moveaxis(counts, -1, 0)
        probabilities = np.moveaxis(transition, -2, 0)
        following = np.zeros_like(counts)
        for start in range(0, len(source_counts), tile):
            rows = slice(start, start + tile)
            following += rng.multinomial(
                np.ascontiguousarray(source_counts[rows]),
                np.ascontiguousarray(probabilities[rows]),
            ).sum(axis=0)
        counts = following
        histograms.append(counts)
    return cumulative_count_bins(tuple(histograms))


def chain_conditional(
    values: RealArray, events: NDArray[np.int64], bins: HistogramBins
) -> RealArray:
    """Select each output read's state-conditioned means on the common bins.

    values is (*points, reads, states, 2), events is (*points, reads) in the
    same output-column order. bins.indices is in logical event order.
    """
    states = np.take_along_axis(
        np.stack(bins.indices, axis=-2), events[..., :, None], axis=-2
    )
    # Gather each I/Q pair together. The selected states are local to each
    # point/read row, so offset them before flattening the state axis.
    rows = np.arange(states.size // states.shape[-1]).reshape(*states.shape[:-1], 1)
    states += rows * values.shape[-2]
    return np.take(values.reshape(-1, 2), states, axis=0)
