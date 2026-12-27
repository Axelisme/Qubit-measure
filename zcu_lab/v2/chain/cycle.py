"""Build and acquire the repeated operation–read–read cycle."""

from collections.abc import Callable

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from numpy.typing import NDArray
from zcu_tools.analysis.readout_chain import readout_chain_correlation
from zcu_tools.analysis.readout_chain.stats import (
    READOUT_CHAIN_STATISTICS,
    ReadoutChainSums,
    readout_chain_round_sums,
)
from zcu_tools.analysis.readout_normalization import ReadoutNormalizer
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.v2.runtime import run_acquire_reduced
from zcu_tools.experiment.v2.runtime.schedule import Schedule, SignalBuffer
from zcu_tools.program.shot_processing import AdditiveShotReducer, ShotIQ
from zcu_tools.program.v2 import PulseReadout, TimelineBuilder, TimelineProgramV2

# Each buffer row holds the statistic sums followed by block and adjacent-pair counts.
_ACQUISITION_COLUMNS = READOUT_CHAIN_STATISTICS + 2


def append_readout_chain_cycle(
    builder: TimelineBuilder,
    readout: PulseReadout,
    operation: Callable[[float], None],
) -> None:
    """Append two phase quartets for one eight-segment acquisition cycle.

    Use a builder with innermost reps and no inter-rep wait. Supply the
    readout and operation described by append_phase_quartet.
    """
    append_phase_quartet(builder, readout, operation)
    append_phase_quartet(builder, readout, operation)


def append_phase_quartet(
    builder: TimelineBuilder,
    readout: PulseReadout,
    operation: Callable[[float], None],
) -> None:
    """Append four operation–read–read segments to the caller's timeline.

    operation appends the drive and/or delays without any reads. Add its
    phase offset in degrees (0, 0, 180, 180) to every drive pulse; a wait-only
    operation ignores it. Both reads use the supplied module and advance past
    its pulse and post-delay without waiting separately for the ADC.
    Builder and operation errors propagate.
    """
    for phase_deg in (0.0, 0.0, 180.0, 180.0):
        operation(phase_deg)
        for _ in range(2):
            builder.emit(readout)
            builder.delay_by_timeline()


def acquire_readout_chain(
    program: TimelineProgramV2,
    coordinates: NDArray[np.float64],
    *,
    readout_ch: int,
    rounds: int,
    context: RunContext,
    ax: Axes,
) -> ReadoutChainSums:
    """Acquire unmasked cycles and plot the running measured correlation.

    Pass a compiled cycle from append_readout_chain_cycle and the 1-D actual
    sweep coordinates in acquisition order, in the units labeled on ax. Pass
    an axes from context.plots with the desired labels. Read one ADC channel.
    Normalize every shot against the first cycle of the first point of the
    first round, and accumulate the 49 sums and both counts. A stop retains
    completed rounds; untouched points have NaN sums and zero counts. Invalid
    masks, normalization and acquisition errors propagate. The correlation
    plot updates once per completed round without error bars.
    """
    fig = ax.get_figure(root=True)
    if fig is None:
        raise ValueError("The readout-chain live axes must belong to a figure")
    (measured,) = ax.plot([], [], "o", color="C0", label="Measured")
    ax.legend(loc="upper right")

    @context.plots.on_plot_thread
    def update(data: NDArray[np.float64]) -> tuple[Artist, ...]:
        correlation = readout_chain_correlation(_unpack_sums(data))
        measured.set_data(coordinates, correlation.r)
        ax.relim()
        ax.autoscale_view()
        return (measured,)

    fig.show()
    normalize = ReadoutNormalizer(reference_reps=1)

    def round_sums(shots: ShotIQ, mask: NDArray[np.bool_]) -> NDArray[np.float64]:
        if not mask.all():
            raise ValueError("Readout-chain acquisition requires unmasked cycles")
        statistics = readout_chain_round_sums(normalize(shots[readout_ch]))
        return np.column_stack(
            (statistics.sums, statistics.block_counts, statistics.pair_counts)
        ).astype(np.float64, copy=False)

    buffer = SignalBuffer(
        (len(coordinates), _ACQUISITION_COLUMNS), dtype=np.float64, on_update=update
    )
    with Schedule(buffer, scope=context.scope) as sched:
        run_acquire_reduced(
            sched,
            program,
            context.soc,
            rounds=rounds,
            reducer=AdditiveShotReducer(round_sums, (_ACQUISITION_COLUMNS,)),
        )
    return _unpack_sums(buffer.array.copy())


def _unpack_sums(data: NDArray[np.float64]) -> ReadoutChainSums:
    # SignalBuffer starts at NaN; an untouched row has zero completed terms.
    counts = np.nan_to_num(data[:, READOUT_CHAIN_STATISTICS:], nan=0.0).astype(np.int64)
    return ReadoutChainSums(
        data[:, :READOUT_CHAIN_STATISTICS], counts[:, 0], counts[:, 1]
    )
