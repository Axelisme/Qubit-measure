"""Package-internal math and grid policy for electrical-delay searches."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray

_EDELAY_BRANCH_OVERSAMPLING = 8.0
_EDELAY_BRANCH_CHUNK_SIZE = 512
_MAX_EDELAY_BRANCH_CANDIDATES = 100_001
_EDELAY_AMBIGUITY_MARGIN = 1e-6


class DelaySearchBoundaryError(ValueError):
    """Internal signal that the current branch-search radius was truncated."""


def is_uniform_frequency_grid(freq_steps: NDArray[np.float64]) -> bool:
    """Check whether the validated adjacent frequency gaps have equal magnitude."""
    abs_steps = np.abs(freq_steps)
    return bool(np.allclose(abs_steps, np.median(abs_steps), rtol=1e-8, atol=0.0))


def max_grid_offset_error(
    offsets: NDArray[np.float64], reconstructed: NDArray[np.float64]
) -> float:
    """Return the largest coordinate discrepancy on a proposed nonempty grid."""
    return float(np.max(np.abs(offsets - reconstructed)))


@dataclass(frozen=True)
class AdjacentPhase:
    """Reusable adjacent-IQ coherence for validated rows on one frequency grid."""

    freqs: NDArray[np.float64]
    signal_rows: NDArray[np.complex128]

    @cached_property
    def gaps(self) -> NDArray[np.float64]:
        return np.diff(self.freqs)

    @cached_property
    def _amplitudes(self) -> NDArray[np.float64]:
        return np.abs(self.signal_rows)

    @cached_property
    def max_amplitude(self) -> NDArray[np.float64]:
        return np.max(self._amplitudes, axis=1, keepdims=True)

    @cached_property
    def phase_pairs(self) -> tuple[NDArray[np.complex128], int]:
        """Return summed adjacent unit-phasor products and the valid pair count."""
        valid = self._amplitudes > self.max_amplitude * 1e-12
        units = np.zeros_like(self.signal_rows)
        units[valid] = self.signal_rows[valid] / self._amplitudes[valid]
        pairs = valid[:, 1:] & valid[:, :-1]
        phase_steps = units[:, 1:] * units[:, :-1].conj()
        return np.sum(pairs * phase_steps, axis=0), int(np.count_nonzero(pairs))

    def score(
        self, delays: NDArray[np.float64], *, chunk_size: int
    ) -> NDArray[np.float64]:
        """Sum the real adjacent-IQ coherence after undoing each trial delay."""
        steps, _ = self.phase_pairs
        scores = np.empty_like(delays)
        for start in range(0, len(delays), chunk_size):
            stop = min(start + chunk_size, len(delays))
            corrections = np.exp(
                2j * np.pi * delays[start:stop, None] * self.gaps[None, :]
            )
            scores[start:stop] = np.real(corrections @ steps)
        return scores


def find_branch(
    coherence: AdjacentPhase,
    rough_edelay: float,
    search_radius: float,
) -> float:
    """Find the nonuniform-grid delay branch from adjacent unit-phasor coherence."""
    if not np.isfinite(search_radius) or search_radius <= 0.0:
        raise ValueError(
            "electrical-delay branch search radius must be positive and finite"
        )

    freq_steps = coherence.gaps
    if not (np.all(freq_steps > 0.0) or np.all(freq_steps < 0.0)):
        raise ValueError("resonance fit frequencies must be strictly monotonic")
    if np.any(coherence.max_amplitude <= 0.0):
        raise ValueError("electrical-delay branch search requires non-zero signal rows")
    if is_uniform_frequency_grid(freq_steps):
        # A uniform grid cannot distinguish delays separated by 1 / |df|. Keep the
        # local alias supplied by get_rough_edelay rather than selecting an arbitrary
        # equivalent branch from a finite global search interval.
        return rough_edelay
    if coherence.phase_pairs[1] < 3:
        raise ValueError(
            "electrical-delay branch search requires at least three valid signal pairs"
        )

    span = float(np.ptp(coherence.freqs))
    candidate_step = 1.0 / (_EDELAY_BRANCH_OVERSAMPLING * span)
    max_steps_each_side = (_MAX_EDELAY_BRANCH_CANDIDATES - 1) // 2
    if search_radius > max_steps_each_side * candidate_step:
        raise ValueError(
            "electrical-delay branch search exceeds the candidate resource limit; "
            "reduce search_radius or pass an explicit edelay"
        )
    steps_each_side = int(np.floor(search_radius / candidate_step))
    candidate_count = 2 * steps_each_side + 1
    if candidate_count > _MAX_EDELAY_BRANCH_CANDIDATES:
        raise ValueError(
            "electrical-delay branch search would require "
            f"{candidate_count} candidates; reduce search_radius or pass an explicit "
            "edelay"
        )
    offsets = candidate_step * np.arange(
        -steps_each_side, steps_each_side + 1, dtype=np.float64
    )
    candidates = rough_edelay + offsets
    scores = coherence.score(candidates, chunk_size=_EDELAY_BRANCH_CHUNK_SIZE)
    scores /= coherence.phase_pairs[1]

    best_score = float(np.max(scores))
    tie_atol = 64.0 * np.finfo(np.float64).eps * max(1.0, abs(best_score))
    tied = np.flatnonzero(scores >= best_score - tie_atol)
    best_index = int(tied[np.argmin(np.abs(offsets[tied]))])
    if best_index == 0 or best_index == candidate_count - 1:
        raise DelaySearchBoundaryError(
            "electrical-delay branch optimum reached the search boundary; increase "
            "search_radius or pass an explicit edelay"
        )

    # Keep the legacy rising shoulders for its ambiguity warning, even where
    # a flat shoulder goes on to a higher peak and find_peaks would skip it.
    peak_indices = (
        np.flatnonzero((scores[1:-1] > scores[:-2]) & (scores[1:-1] >= scores[2:])) + 1
    )
    other_peaks = peak_indices[peak_indices != best_index]
    score_margin = (
        best_score - float(np.max(scores[other_peaks]))
        if len(other_peaks) > 0
        else None
    )
    if score_margin is not None and score_margin < _EDELAY_AMBIGUITY_MARGIN:
        warnings.warn(
            "electrical-delay branch search is ambiguous; using the strongest "
            "adjacent-phase-coherence branch",
            RuntimeWarning,
            stacklevel=2,
        )

    return float(candidates[best_index])
