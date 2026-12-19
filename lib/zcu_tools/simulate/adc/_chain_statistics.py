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
        # Consume the same stream source by source, then point by point in
        # C order. Only the reduction over sources is shared.
        source_counts = np.ascontiguousarray(np.moveaxis(counts, -1, 0))
        probabilities = np.ascontiguousarray(np.moveaxis(transition, -2, 0))
        counts = rng.multinomial(source_counts, probabilities).sum(axis=0)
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
    return np.take_along_axis(values, states[..., None], axis=-2)
