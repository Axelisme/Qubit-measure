"""Select occupations and cache the wide photon blocks needed for their pulls."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import groupby
from math import sqrt

import numpy as np
from numpy.typing import NDArray

from tools._readout_fock_branch import FockLadders, window_stride
from tools.readout_fock_limits import MAX_ERROR_OVER_KAPPA, Deviation


def sample_occupations(points: list[Deviation], stride: int, every: int) -> set[int]:
    """Keep segment ends and neighbors, the base peak, and one per m occupied blocks."""
    count = len(points)
    if every == 1 or count <= 4:
        return set(range(count))
    blocks: dict[int, list[int]] = {}
    for i, point in enumerate(points):
        blocks.setdefault(int(point.photons // stride), []).append(i)
    chosen = {
        0,
        1,
        count - 2,
        count - 1,
        max(range(count), key=lambda i: abs(points[i].pull)),
    }
    for block, members in list(blocks.items())[::every]:
        center = stride * (block + 0.5)
        chosen.add(min(members, key=lambda i: abs(points[i].photons - center)))
    return chosen


def refine_occupations(
    points: list[Deviation], sampled: dict[int, Deviation], stride: int
) -> set[int]:
    """Recheck occupations around window shifts above half the remaining margin."""
    if not sampled:
        return set()
    peak = max(abs(point.pull) for point in sampled.values())
    margin = max(0.0, MAX_ERROR_OVER_KAPPA - peak)
    extra = set()
    for i, point in sampled.items():
        if abs(point.pull - points[i].pull) > margin / 2:
            radius = 3 * sqrt(point.photons) + stride
            extra.update(
                j
                for j, p in enumerate(points)
                if abs(p.photons - point.photons) <= radius
            )
        if abs(point.pull) > MAX_ERROR_OVER_KAPPA and i:
            # A threshold bracket must use adjacent points of the original grid.
            extra.add(i - 1)
    return extra


@dataclass(frozen=True)
class WindowCoverage:
    """Wide-window core block counts for the requested photon span.

    solved_blocks counts blocks the scan actually dressed; full_blocks counts
    all blocks that overlap the requested span.
    """

    solved_blocks: int
    full_blocks: int


class WindowCache:
    """Dress each requested stride block once, sharing it across all levels."""

    def __init__(self, span: tuple[int, int], width: int) -> None:
        first, last = span
        self.stride = window_stride(width)
        self._span = span
        self._solved: set[int] = set()
        self._energies = np.empty((3, last - first))
        self._overlap = np.empty_like(self._energies)

    def _blocks(self, span: tuple[int, int]) -> range:
        first, last = span
        return range(first // self.stride, (last - 1) // self.stride + 1)

    def _slice(self, span: tuple[int, int]) -> slice:
        origin = self._span[0]
        return slice(span[0] - origin, span[1] - origin)

    def populate(
        self,
        spans: Iterable[tuple[int, int]],
        dress: Callable[[tuple[int, int]], FockLadders],
    ) -> None:
        """Fill all the requested Poisson supports; gaps are never extrapolated."""
        missing = {
            block for span in spans for block in self._blocks(span)
        } - self._solved
        for _, group in groupby(
            enumerate(sorted(missing)), key=lambda row: row[1] - row[0]
        ):
            blocks = [block for _, block in group]
            span = (
                max(self._span[0], blocks[0] * self.stride),
                min(self._span[1], (blocks[-1] + 1) * self.stride),
            )
            ladders = dress(span)
            columns = self._slice(span)
            self._energies[:, columns] = ladders.energies_ghz
            self._overlap[:, columns] = ladders.overlap
            self._solved.update(blocks)

    def ladder(
        self, level: int, span: tuple[int, int]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return energies and overlaps for a populated support."""
        if not self._solved.issuperset(self._blocks(span)):
            raise ValueError("uncached wide-window photon support")
        columns = self._slice(span)
        return self._energies[level, columns], self._overlap[level, columns]

    def coverage(self) -> WindowCoverage:
        """Return solved and available core block counts for the cache span."""
        return WindowCoverage(len(self._solved), len(self._blocks(self._span)))
