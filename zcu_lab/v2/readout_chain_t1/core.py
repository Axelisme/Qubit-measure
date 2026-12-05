"""Measure T1 readout-chain statistics without a qubit drive pulse."""

from dataclasses import dataclass
from typing import Annotated, ClassVar

import numpy as np
from matplotlib.artist import Artist
from matplotlib.container import ErrorbarContainer
from numpy.typing import NDArray
from pydantic import Field
from zcu_tools.analysis.readout_chain_correlation import readout_chain_correlation
from zcu_tools.analysis.readout_chain_stats import n90_sums
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.experiment import (
    Experiment,
    GroupedAxesSpec,
    GroupedLoadData,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
)
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.v2.runtime.schedule import Schedule, SignalBuffer
from zcu_tools.experiment.v2.utils.round_zcu import sweep2array
from zcu_tools.program.shot_processing import AdditiveShotReducer, ShotIQ
from zcu_tools.program.v2 import PulseReadout, SweepCfg, TimelineBuilder

_SEGMENTS = 8
_N90 = 90
# Each buffer row contains N90, cycle count, then the sum, sum of squares, and
# count of finite round correlations. The last three columns are live only.
_ACQUISITION_COLUMNS = _N90 + 4


class ReadoutChainT1Cfg(ConfigBase):
    """Single-tone readout, linear wait sweep in µs, and acquisition counts.

    readout configures all sixteen reads in a cycle. delay is the wait before
    each pair. reps counts cycles per point per round; rounds counts repeated
    acquisitions. Both counts must be positive. There is no inter-cycle wait.
    """

    readout: Annotated[PulseReadout.Cfg, FieldMeta(label="Readout")]
    delay: Annotated[
        SweepCfg,
        FieldMeta(label="Wait before each read pair", unit="µs"),
    ]
    reps: Annotated[
        int,
        Field(gt=0),
        FieldMeta(
            label="Reps",
            unit="count",
            description=(
                "Number of repetitions per round. Each repetition runs one cycle "
                "of eight wait–read–read segments."
            ),
        ),
    ] = 1000
    rounds: Annotated[
        int,
        Field(gt=0),
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Number of software acquisition rounds.",
        ),
    ] = 6


@dataclass(frozen=True)
class ReadoutChainT1Result:
    """Quantized delays (µs), N90 sums, and completed cycles at each point.

    delays is float64 (points,). n90_sums is float64 (points, 90) in N90
    order and uses the acquisition IQ unit without further normalization.
    cycle_counts is int64 (points,). An unmeasured point has count zero and
    NaN sums. To obtain moment means, divide each measured row by its count.
    """

    delays: NDArray[np.float64]
    n90_sums: NDArray[np.float64]
    cycle_counts: NDArray[np.int64]


def _restore_result(data: GroupedLoadData[ReadoutChainT1Cfg]) -> ReadoutChainT1Result:
    sums = data.variable("n90_sums")
    cycles = data.variable("cycle_counts")
    delays = sums.axes[1]
    if not np.array_equal(delays, cycles.axes[0]):
        raise ValueError("N90 sums and cycle counts must share the same delay axis")
    return ReadoutChainT1Result(delays, sums.z, cycles.z)


_DELAY_AXIS = VariableAxisSpec(label="Delay", unit="s", field_name="delays", scale=1e-6)


class ReadoutChainT1Exp(Experiment[ReadoutChainT1Result, ReadoutChainT1Cfg]):
    """Acquire N90 from eight wait/read/read segments per cycle.

    AXES_SPEC maps delays, N90 sums and cycle counts to Native readout_chain_t1
    data. Individual IQ shots are neither returned nor persisted.
    """

    AXES_SPEC: ClassVar[GroupedAxesSpec[ReadoutChainT1Result, ReadoutChainT1Cfg]] = (
        GroupedAxesSpec(
            variables=(
                VariableSpec(
                    variable="n90_sums",
                    axes=(
                        VariableAxisSpec(
                            label="N90 statistic", unit="", values=tuple(range(_N90))
                        ),
                        _DELAY_AXIS,
                    ),
                    z=VariableZSpec("n90_sums", label="N90 sums", unit=""),
                ),
                VariableSpec(
                    variable="cycle_counts",
                    axes=(_DELAY_AXIS,),
                    z=VariableZSpec(
                        "cycle_counts", label="Cycles", unit="count", dtype=np.int64
                    ),
                ),
            ),
            result_type=ReadoutChainT1Result,
            cfg_type=ReadoutChainT1Cfg,
            cfg_schema_version="1.0",
            tag="readout_chain_t1",
            result_builder=_restore_result,
            labber_layout="independent",
        )
    )

    def run(
        self, cfg: ReadoutChainT1Cfg, /, *, context: RunContext
    ) -> ReadoutChainT1Result:
        """Sweep the wait in a cycle of eight read pairs, without driving the qubit.

        Use context for acquisition and plot projected IQ correlation across
        each wait. Accumulate sums and counts over completed rounds only. The
        plot uses round-to-round scatter for the error bars. Timing, acquisition
        and invalid sweep errors propagate; cancellation keeps completed rounds.
        """
        delays = sweep2array(cfg.delay, "time", {"soccfg": context.soccfg})
        builder = TimelineBuilder(
            context.soccfg, reps=cfg.reps, relax_delay=0.0, reps_innermost=True
        )
        delay = builder.add_sweep("delay", cfg.delay)
        readout = PulseReadout("readout", cfg.readout)
        for _ in range(_SEGMENTS):
            builder.delay(delay)
            for _ in range(2):
                builder.emit(readout)
                # Finish the generator timeline (including post-delay) and ADC window.
                builder.delay_by_timeline()
                builder.delay_auto()
        program = builder.build()

        fig, ax = context.plots.subplots(num="measurement")
        ax.set(
            title="Readout-chain T1",
            xlabel="Wait τ (µs)",
            ylabel="Correlation of the reads around the wait, r(τ)",
        )
        measured: ErrorbarContainer | None = None

        @context.plots.on_plot_thread
        def update(data: NDArray[np.float64]) -> tuple[Artist, ...]:
            nonlocal measured
            correlation = readout_chain_correlation(data[:, :_N90], _cycle_counts(data))
            if measured is not None:
                measured.remove()
                ax.relim()
            measured = ax.errorbar(
                delays,
                correlation.values,
                yerr=_round_sem(data),
                fmt="o",
                color="C0",
                capsize=3,
                label="Measured",
            )
            ax.legend()
            return (fig,)

        fig.show()

        def round_sums(shots: ShotIQ, mask: NDArray[np.bool_]) -> NDArray[np.float64]:
            if not mask.all():
                raise ValueError("Readout-chain acquisition requires unmasked cycles")
            reads = shots[cfg.readout.ro_ch]
            points, cycles = reads.shape[:2]
            sums = n90_sums(reads.reshape(points, cycles, _SEGMENTS, 2, 2))
            counts = np.full(points, cycles, dtype=np.int64)
            correlation = readout_chain_correlation(sums, counts).values
            finite = np.isfinite(correlation)
            values = np.where(finite, correlation, 0.0)
            return np.column_stack((sums, counts, values, values**2, finite)).astype(
                np.float64, copy=False
            )

        buffer = SignalBuffer(
            (len(delays), _ACQUISITION_COLUMNS), dtype=np.float64, on_update=update
        )
        with Schedule(buffer, scope=context.scope) as sched:
            sched.run_acquire_summed(
                program,
                context.soc,
                rounds=cfg.rounds,
                reducer=AdditiveShotReducer(round_sums, (_ACQUISITION_COLUMNS,)),
            )
        data = buffer.array
        return ReadoutChainT1Result(delays, data[:, :_N90].copy(), _cycle_counts(data))


def _cycle_counts(data: NDArray[np.float64]) -> NDArray[np.int64]:
    cycles = data[:, _N90]
    return np.where(np.isnan(cycles), 0, cycles).astype(np.int64)


def _round_sem(data: NDArray[np.float64]) -> NDArray[np.float64]:
    total, squares, count = data[:, _N90 + 1 :].T
    mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    centered_squares = np.maximum(squares - total * mean, 0.0)
    squared_sem = np.divide(
        centered_squares,
        count * (count - 1),
        out=np.full_like(total, np.nan),
        where=count > 1,
    )
    return np.sqrt(squared_sem)
