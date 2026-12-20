"""Draw event starts and hand off sampled path states without memoizing them."""

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulate.boundary import SamplingIdentity
from zcu_tools.simulate.compilation import warmup_njit

from ._jump_paths import JumpPaths
from ._jump_transfer import then_depart
from ._sampling_rng import SamplingPurpose, sampling_rng
from .model import RealArray
from .projection import ProjectionChain, ProjectionReadout

if TYPE_CHECKING:
    from ._path_sampling import EventPlanMemo


@warmup_njit(
    "(float64[:, :, ::1], float64[:, ::1], none)",
    "(float64[:, :, ::1], float64[:, ::1], int64[:, ::1])",
    nogil=True,
)
def _classify_chain_states(cdf, uniforms, previous):
    """Gather the CDF row inside the shot loop; ignore the final boundary."""
    states = np.empty(uniforms.shape, np.int64)
    for point in range(states.shape[0]):
        for shot in range(len(states[point])):
            row = 0 if previous is None else previous[point, shot]
            # Probe the carry state's interval first. This is the same
            # right-sided CDF test even with tied or missing boundaries.
            value = uniforms[point, shot]
            if (row == 0 or value >= cdf[point, row, row - 1]) and (
                row == cdf.shape[2] - 1 or value < cdf[point, row, row]
            ):
                states[point, shot] = row
            else:
                states[point, shot] = np.searchsorted(
                    cdf[point, row, :-1], value, side="right"
                )
    return states


@warmup_njit(
    "(int64[:, ::1], int64[::1], float64[::1], int64[::1], float64[::1], int64[::1])",
    nogil=True,
)
def _follow_wave(states, points, cutoff, shots, right, targets):
    reps = states.shape[1]
    for index in range(len(shots)):
        row = shots[index] // reps
        if targets[index] >= 0 and right[index] < cutoff[row]:
            states[points[row], shots[index] % reps] = targets[index]


class EventDraw(NamedTuple):
    """Shot states for one read and optional call-local free time to hand off."""

    states: NDArray[np.int64]
    remaining: RealArray | None

    def follow(
        self, points: NDArray[np.int64], paths: JumpPaths, end_ns: float
    ) -> None:
        """Update shot states and remaining time in place for these point rows.

        Call after sampling this event's paths and before advancing the event
        iterator. Retain jumps strictly before the window end and within the
        free-time budget measured from the path start.
        """
        if self.remaining is None or end_ns <= paths.start:
            return
        if len(points) == 1 and type(paths.start) in (float, np.float64):
            point = points[0]
            duration = self.remaining[point]
            if duration <= 0:
                return
            cutoff = np.array([min(paths.start + duration, end_ns)])
            self.remaining[point] = max(duration - (end_ns - paths.start), 0)
        else:
            durations = self.remaining[points]
            if not np.any(durations > 0):
                return
            cutoff = np.minimum(paths.start + durations, end_ns)
            self.remaining[points] = np.maximum(durations - (end_ns - paths.start), 0)
        for step in paths.steps:
            _follow_wave(
                self.states, points, cutoff, step.shots, step.right, step.targets
            )


def _cdf(
    memo: "EventPlanMemo | None", event: int, rows: Callable[[], RealArray]
) -> RealArray:
    if memo is None:
        return rows().cumsum(axis=-1)
    return memo.chain_cdf(event, rows)


def _interval_rows(
    chain: ProjectionChain, interval: int, remaining: RealArray
) -> RealArray:
    n = chain.initial.shape[-1]
    return then_depart(
        chain.rates_per_ns, remaining, chain.departures[interval].reshape((-1, n, n))
    )


def _chain_events(
    chain: ProjectionChain,
    reps: int,
    identity: SamplingIdentity,
    memo: "EventPlanMemo | None",
    *,
    flat: bool,
) -> Iterator[EventDraw]:
    n = chain.initial.shape[-1]
    initial = chain.initial.reshape((-1, 1, n))
    shape = (len(initial), reps)
    points = np.arange(len(initial))[:, None]
    previous = None
    cdf = _cdf(memo, 0, lambda: initial)
    for event in range(len(chain.free_ns) + 1):
        rng = sampling_rng(identity, SamplingPurpose.INITIAL_STATE, event)
        uniforms = rng.random(shape)
        if flat:
            states = _classify_chain_states(cdf, uniforms, previous)
        else:
            selected = cdf[..., :-1] if previous is None else cdf[points, previous, :-1]
            states = np.sum(uniforms[..., None] >= selected, axis=-1)
        if event == len(chain.free_ns):
            yield EventDraw(states, None)  # No outgoing interval in the terminal read.
            return
        free = chain.free_ns[event].ravel()
        remaining = free.copy() if np.any(free) else None
        # The observer updates these shot-local states, independently of the CDF.
        yield EventDraw(states, remaining)
        previous = states
        if remaining is None:
            table = chain.transitions[event].reshape((-1, n, n))
            cdf = _cdf(memo, event + 1, lambda table=table: table)
        else:
            cdf = _cdf(
                memo,
                event + 1,
                lambda event=event, remaining=remaining: _interval_rows(
                    chain, event, remaining
                ),
            )


def event_states(
    readout: ProjectionReadout | ProjectionChain,
    reps: int,
    identity: SamplingIdentity,
    *,
    memo: "EventPlanMemo | None",
    flat: bool,
) -> Iterator[EventDraw]:
    """Yield initial shot states in event order, one draw at a time.

    Finish sampling the current draw, including any in-place follow calls,
    before requesting the next draw. For a chain, the next draw uses those
    updated states and remaining free time.
    """
    if isinstance(readout, ProjectionChain):
        yield from _chain_events(readout, reps, identity, memo, flat=flat)
        return
    weights = readout.weights.reshape((-1, readout.weights.shape[-1]))
    shape = (len(weights), reps)
    if weights.shape[-1] == 1:
        outcomes = np.zeros(shape, dtype=np.int64)
    else:
        mixture_rng = sampling_rng(identity, SamplingPurpose.MIXTURE_OUTCOME)
        outcomes = np.sum(
            mixture_rng.random(shape)[..., None]
            >= weights.cumsum(axis=-1)[:, None, :-1],
            axis=-1,
        )
    for event, populations in enumerate(readout.populations):
        rng = sampling_rng(identity, SamplingPurpose.INITIAL_STATE, event)
        probabilities = populations.reshape((*weights.shape, -1))
        selected = probabilities[np.arange(len(weights))[:, None], outcomes]
        yield EventDraw(
            np.sum(
                rng.random(shape)[..., None] >= selected.cumsum(axis=-1)[..., :-1],
                axis=-1,
            ),
            None,
        )
