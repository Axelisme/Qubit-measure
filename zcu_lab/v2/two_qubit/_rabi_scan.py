"""Count-array records for two-line duration scans."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.v2.runtime import Schedule, SignalBuffer, run_acquire_reduced
from zcu_tools.program.v2 import TimelineProgramV2
from zcu_tools.program.v2.read_axes import product_sums

from ._readout import PairStats


@dataclass(frozen=True)
class RabiScanResult:
    """Coordinates, played durations in us and unchanged float64 class counts.

    coordinates are relative phase degrees or common MHz frequency, as named by
    the leaf AXES_SPEC. stats has axes (coordinate, duration, Qubit1 class,
    Qubit2 class) after any herald selection. Unmeasured points
    remain NaN; completed rounds survive
    cancellation. There is no shot axis or IQ. The RunContext stop signal carries
    only a stop request and reason. Execution errors propagate from run as
    exceptions; a normal return after a stop request may contain partial counts.
    """

    coordinates: NDArray[np.float64]
    durations: NDArray[np.float64]
    stats: PairStats


def acquire_duration_scan(
    axes: tuple[NDArray[np.float64], NDArray[np.float64]],
    build: Callable[[float | None], TimelineProgramV2],
    update_view: Callable[[PairStats], None],
    *,
    hardware_duration: bool,
    rounds: int,
    context: RunContext,
) -> PairStats:
    """Acquire a coordinate × duration map and send partial maps in the same order.

    axes holds the coordinate and duration vectors. build(None) compiles both hardware axes. Otherwise build(duration) compiles
    just the coordinate axis at that duration, keeping the terminal readout
    settings invariant across programs. update_view is the caller's plot-thread
    callback. The first program supplies the trailing class axes for the whole
    scan; acquisition errors propagate and stopped scans retain completed counts.
    """
    coordinates, durations = axes
    first_duration = None if hardware_duration else float(durations[0])
    first = build(first_duration)
    reducer = product_sums(first, PairStats.axes)

    def stats(sums: NDArray[np.float64]) -> PairStats:
        ordered = sums if hardware_duration else sums.swapaxes(0, 1)
        return PairStats(ordered, classes=reducer.classes)

    shape = (len(coordinates), len(durations))
    buffer = SignalBuffer(
        (*(shape if hardware_duration else shape[::-1]), *reducer.feature_shape),
        dtype=np.float64,
        on_update=lambda sums: update_view(stats(sums)),
    )
    with Schedule(buffer, scope=context.scope) as sched:
        if hardware_duration:
            run_acquire_reduced(
                sched, first, context.soc, reducer=reducer, rounds=rounds
            )
        else:
            for duration, step in sched.scan("duration", durations.tolist()):
                prog = first if duration == first_duration else build(duration)
                run_acquire_reduced(
                    step,
                    prog,
                    context.soc,
                    reducer=reducer
                    if prog is first
                    else product_sums(prog, PairStats.axes),
                    rounds=rounds,
                )
    return stats(buffer.array)
