"""Receiver-independent continuous-time Markov paths for one shot group."""

from typing import NamedTuple

import numpy as np
from numba import types
from numpy.typing import NDArray

from zcu_tools.simulate.compilation import warmup_njit

from .model import RealArray

_MIN_RECIPROCAL_RATE = 1.0 / float(np.finfo(np.float64).max)


def can_precompute_wait_scales(rates: RealArray) -> bool:
    # Every positive total is at least one of its directional rates. If a
    # reciprocal might overflow, let NumPy invert only the rates actually drawn
    # so warnings and the caller's errstate match the general observer.
    return bool(np.min(rates, where=rates > 0, initial=np.inf) > _MIN_RECIPROCAL_RATE)


def _rate_totals(rates: RealArray) -> RealArray:
    totals = rates.sum(axis=0)
    if not np.isfinite(totals).all():
        raise ValueError("transition rate totals must be finite")
    return totals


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
    scales: RealArray
    cdf: RealArray

    @classmethod
    def prepare(cls, rates: RealArray) -> "PathRates":
        totals = _rate_totals(rates)
        # Same sequential sum along the destination axis as the per-wave CDF.
        scales = np.full_like(totals, np.inf)
        np.divide(1.0, totals, out=scales, where=totals > 0)
        return cls(totals, scales, np.ascontiguousarray(rates.cumsum(axis=0)[:-1].T))


PATH_RATES_TYPE = types.NamedTuple(
    (types.float64[::1], types.float64[::1], types.float64[:, ::1]), PathRates
)


@warmup_njit("(int64[::1], float64, float64, PATH_RATES_TYPE, npy_rng)", nogil=True)
def draw_waves(initial, start, end, rates, rng):
    """Draw each wave's positive-rate waits before its continuing destinations."""
    terminal = np.nextafter(end, np.inf)
    active = np.arange(len(initial), dtype=np.int64)
    current = initial.copy()
    left = np.full(len(initial), start, dtype=np.float64)
    moving = np.empty(len(initial), dtype=np.int64)
    steps = []
    while len(active):
        right = np.full(len(active), terminal, dtype=np.float64)
        targets = np.full(len(active), -1, dtype=np.int64)
        count = 0
        unresolved = False
        for i in range(len(active)):
            state = current[i]
            if rates.totals[state] > 0:
                time = left[i] + rng.exponential(rates.scales[state])
                unresolved |= time <= left[i]
                if time < end:
                    moving[count] = i
                    count += 1
                    right[i] = time
        if unresolved:
            raise ValueError(
                "transition times are below floating-point time resolution"
            )
        next_active = np.empty(count, dtype=np.int64)
        for j in range(count):
            i = moving[j]
            state = current[i]
            uniform = rng.random() * rates.totals[state]
            target = np.searchsorted(rates.cdf[state], uniform, side="right")
            targets[i] = current[j] = target
            next_active[j] = active[i]
            left[j] = right[i]
        steps.append(PathStep(active, right, targets))
        active = next_active
    return steps


class JumpPaths(NamedTuple):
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

    initial: NDArray[np.int64]
    start: float
    steps: tuple[PathStep, ...]

    @classmethod
    def draw(
        cls,
        initial: NDArray[np.int64],
        start: float,
        end: float,
        rates: RealArray,
        rng: np.random.Generator,
    ) -> "JumpPaths":
        """Draw the general observer's shared path waves in waiting/destination order."""
        states = initial.copy()
        left = np.full(len(states), start, dtype=float)
        active = np.arange(len(states), dtype=np.int64)
        totals = _rate_totals(rates)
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
            cumulative = np.cumsum(rates[:, current], axis=0)
            destinations = (uniforms[None, :] >= cumulative[:-1]).sum(axis=0)
            targets[continuing] = destinations
            steps.append(PathStep(active, right, targets))
            active = next_active
            states[active] = destinations
            left[active] = jumps[continuing]
        return cls(initial.copy(), start, tuple(steps))
