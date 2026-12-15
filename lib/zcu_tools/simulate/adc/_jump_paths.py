"""Receiver-independent continuous-time Markov paths for one shot group."""

from typing import NamedTuple

import numpy as np
from numba import njit
from numpy.typing import NDArray

from .model import RealArray


class PathStep(NamedTuple):
    """One wave of path segments, including the final segment of each shot.

    shots: int64 active shot indices in strictly increasing order. The
    aligned right array contains emitted-ns segment ends, with the terminal
    boundary advanced one ULP to include the final sample. targets contains
    aligned int64 destination states, or -1 for terminal segments. The path
    owns these arrays and shares them read-only with all cavity/receiver workspaces.
    """

    shots: NDArray[np.int64]
    right: RealArray
    targets: NDArray[np.int64]


class PathRates(NamedTuple):
    """Call-local CTMC totals and destination CDF indexed by source state."""

    totals: RealArray
    cdf: RealArray

    @classmethod
    def prepare(cls, rates: RealArray) -> "PathRates":
        totals = rates.sum(axis=0)
        if not np.isfinite(totals).all():
            raise ValueError("transition rate totals must be finite")
        # Same sequential sum along the destination axis as the per-wave CDF.
        return cls(totals, np.ascontiguousarray(rates.cumsum(axis=0)[:-1].T))


@njit(nogil=True, cache=True)
def _destinations(cdf, current, uniforms):
    targets = np.empty(len(current), dtype=np.int64)
    for i, state in enumerate(current):
        targets[i] = np.searchsorted(cdf[state], uniforms[i], side="right")
    return targets


class JumpPaths:
    """Draw complete CTMC paths once for all carriers, receivers and windows.

    initial: valid int64 (shot,) model-state indices, retained independently.
    start/end: finite emitted-ns population origin and latest sample boundary.
    rates: validated [target,source] directional rates. rng: caller-local stream.
    steps: tuple of PathStep waves with no jump-count conditioning or cutoff.
    With no shots there are no waves. Otherwise the first wave's shots are
    arange(len(initial)); each later wave's shots are the preceding wave's
    shots whose targets are nonnegative, in the same increasing order.
    No field, receiver noise or interpolation is stored. Invalid rate totals or
    unresolved floating-point jump times raise ValueError.
    """

    def __init__(
        self,
        initial: NDArray[np.int64],
        start: float,
        end: float,
        rates: RealArray,
        rng: np.random.Generator,
        *,
        prepared: PathRates | None = None,
    ) -> None:
        self.initial = initial.copy()
        self.start = start
        states = initial.copy()
        left = np.full(len(states), start, dtype=float)
        active = np.arange(len(states), dtype=np.int64)
        totals = rates.sum(axis=0) if prepared is None else prepared.totals
        if prepared is None and not np.isfinite(totals).all():
            raise ValueError("transition rate totals must be finite")
        terminal = np.nextafter(end, np.inf)
        steps = []
        while len(active):
            total = totals[states[active]]
            waiting = np.full(len(active), np.inf)
            moving = total > 0
            waiting[moving] = rng.exponential(1 / total[moving])
            jumps = left[active] + waiting
            if np.any(moving & (jumps <= left[active])):
                raise ValueError(
                    "transition times are below floating-point time resolution"
                )
            continuing = jumps < end
            right = np.where(continuing, jumps, terminal)
            targets = np.full(len(active), -1, dtype=np.int64)
            next_active = active[continuing]
            current = states[next_active]
            uniforms = rng.random(len(current)) * totals[current]
            if prepared is None:
                cumulative = np.cumsum(rates[:, current], axis=0)
                destinations = (uniforms[None, :] >= cumulative[:-1]).sum(axis=0)
            else:
                destinations = _destinations(prepared.cdf, current, uniforms)
            targets[continuing] = destinations
            steps.append(PathStep(active, right, targets))
            active = next_active
            states[active] = destinations
            left[active] = jumps[continuing]
        self.steps = tuple(steps)
