"""Measure T1 readout-chain statistics without a qubit drive pulse."""

from dataclasses import dataclass
from typing import Annotated, ClassVar

import numpy as np
from matplotlib.artist import Artist
from numpy.typing import NDArray
from pydantic import BaseModel, Field, field_validator
from zcu_tools.analysis.failure import AnalysisFailed
from zcu_tools.analysis.readout_chain_stats import (
    READOUT_CHAIN_STATISTICS,
    ReadoutChainSums,
    readout_chain_round_sums,
)
from zcu_tools.analysis.readout_chain_t1 import readout_chain_correlation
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
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.v2.runtime.schedule import Schedule, SignalBuffer
from zcu_tools.experiment.v2.utils.round_zcu import sweep2array
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.shot_processing import AdditiveShotReducer, ShotIQ
from zcu_tools.program.v2 import PulseReadout, SweepCfg, TimelineBuilder

_SEGMENTS = 8
_MIN_WAIT_POINTS = 31
# Each buffer row holds the sums followed by block and adjacent-pair counts.
_ACQUISITION_COLUMNS = READOUT_CHAIN_STATISTICS + 2


class ReadoutChainT1Cfg(ConfigBase):
    """Single-tone readout, linear wait sweep in µs, and acquisition counts.

    readout configures all sixteen reads in a cycle. delay is the wait before
    each pair and needs at least 31 points. reps counts cycles per point per
    round; rounds counts repeated acquisitions. Both counts must be positive.
    There is no inter-cycle wait.
    """

    readout: Annotated[PulseReadout.Cfg, FieldMeta(label="Readout")]
    delay: Annotated[
        SweepCfg,
        FieldMeta(
            label="Wait before each read pair",
            unit="µs",
            description=f"Set a wait sweep with at least {_MIN_WAIT_POINTS} points.",
        ),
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
    ] = 10

    @field_validator("delay")
    @classmethod
    def _require_wait_points(cls, sweep: SweepCfg) -> SweepCfg:
        if sweep.expts < _MIN_WAIT_POINTS:
            raise ValueError(
                f"Readout-chain T1 requires at least {_MIN_WAIT_POINTS} wait points."
            )
        return sweep


@dataclass(frozen=True)
class ReadoutChainT1Result:
    """Delays and measured sums from completed rounds.

    delays is float64 (points,), in µs. sums is float64 (points, 49), in
    acquisition IQ units. block_counts and pair_counts are int64 (points,)
    term counts for the per-block and adjacent-pair sums, respectively.
    A point without a completed round has NaN sums and zero counts.
    """

    delays: NDArray[np.float64]
    sums: NDArray[np.float64]
    block_counts: NDArray[np.int64]
    pair_counts: NDArray[np.int64]


class ReadoutChainT1Analysis(BaseModel):
    """Primary analysis result, not yet produced by the 49-statistic fit."""


def _restore_result(data: GroupedLoadData[ReadoutChainT1Cfg]) -> ReadoutChainT1Result:
    sums = data.variable("sums")
    blocks = data.variable("block_counts")
    pairs = data.variable("pair_counts")
    delays = sums.axes[1]
    if not (
        np.array_equal(delays, blocks.axes[0]) and np.array_equal(delays, pairs.axes[0])
    ):
        raise ValueError("Readout-chain sums and counts must share the same delay axis")
    return ReadoutChainT1Result(delays, sums.z, blocks.z, pairs.z)


_DELAY_AXIS = VariableAxisSpec(label="Delay", unit="s", field_name="delays", scale=1e-6)


class ReadoutChainT1Exp(Experiment[ReadoutChainT1Result, ReadoutChainT1Cfg]):
    """Acquire sums from eight wait/read/read segments per cycle.

    AXES_SPEC maps delays, 49 sums and both term counts to native data.
    Individual IQ shots are neither returned nor persisted.
    """

    AXES_SPEC: ClassVar[GroupedAxesSpec[ReadoutChainT1Result, ReadoutChainT1Cfg]] = (
        GroupedAxesSpec(
            variables=(
                VariableSpec(
                    variable="sums",
                    axes=(
                        VariableAxisSpec(
                            label="Statistic",
                            unit="",
                            values=tuple(range(READOUT_CHAIN_STATISTICS)),
                        ),
                        _DELAY_AXIS,
                    ),
                    z=VariableZSpec("sums", label="Sums", unit="", dtype=np.float64),
                ),
                # An integer scale keeps count datasets int64 on disk.
                VariableSpec(
                    variable="block_counts",
                    axes=(_DELAY_AXIS,),
                    z=VariableZSpec(
                        "block_counts",
                        label="Blocks",
                        unit="count",
                        dtype=np.int64,
                        scale=1,
                    ),
                ),
                VariableSpec(
                    variable="pair_counts",
                    axes=(_DELAY_AXIS,),
                    z=VariableZSpec(
                        "pair_counts",
                        label="Adjacent pairs",
                        unit="count",
                        dtype=np.int64,
                        scale=1,
                    ),
                ),
            ),
            result_type=ReadoutChainT1Result,
            cfg_type=ReadoutChainT1Cfg,
            cfg_schema_version="4.0",
            tag="readout_chain_t1",
            result_builder=_restore_result,
            labber_layout="independent",
        )
    )

    def run(
        self, cfg: ReadoutChainT1Cfg, /, *, context: RunContext
    ) -> ReadoutChainT1Result:
        """Sweep the wait in a cycle of eight read pairs, without driving the qubit.

        Use context for acquisition and plot the measured adjacent read-pair
        correlation without error bars. Timing, acquisition and invalid sweep
        errors propagate. Cancellation keeps the sums and counts of completed rounds.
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
            ylabel="Read-pair correlation r(τ)",
        )
        (measured,) = ax.plot([], [], "o", color="C0", label="Measured")
        ax.legend(loc="upper right")

        @context.plots.on_plot_thread
        def update(data: NDArray[np.float64]) -> tuple[Artist, ...]:
            correlation = readout_chain_correlation(_unpack_sums(data))
            measured.set_data(delays, correlation.r)
            ax.relim()
            ax.autoscale_view()
            return (measured,)

        fig.show()

        def round_sums(shots: ShotIQ, mask: NDArray[np.bool_]) -> NDArray[np.float64]:
            if not mask.all():
                raise ValueError("Readout-chain acquisition requires unmasked cycles")
            statistics = readout_chain_round_sums(shots[cfg.readout.ro_ch])
            return np.column_stack(
                (statistics.sums, statistics.block_counts, statistics.pair_counts)
            ).astype(np.float64, copy=False)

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
        statistics = _unpack_sums(buffer.array)
        return ReadoutChainT1Result(
            delays,
            statistics.sums.copy(),
            statistics.block_counts,
            statistics.pair_counts,
        )

    def analyze(
        self,
        source: RunRecord[ReadoutChainT1Cfg, ReadoutChainT1Result],
        options: None,
        *,
        plots: Plots,
    ) -> ReadoutChainT1Analysis:
        """Reject Analyze until the 49-statistic fit is connected."""
        del source, options, plots
        raise AnalysisFailed(
            "Readout-chain T1: the 49-statistic fit is not wired up yet."
        )


def _unpack_sums(data: NDArray[np.float64]) -> ReadoutChainSums:
    # SignalBuffer starts at NaN; an untouched row has zero completed terms.
    counts = np.nan_to_num(data[:, READOUT_CHAIN_STATISTICS:], nan=0.0).astype(np.int64)
    return ReadoutChainSums(
        data[:, :READOUT_CHAIN_STATISTICS], counts[:, 0], counts[:, 1]
    )
