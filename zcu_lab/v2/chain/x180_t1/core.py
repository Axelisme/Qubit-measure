"""Measure relaxation after X180 with consecutive read pairs and no reset."""

from dataclasses import dataclass
from typing import Annotated, ClassVar

import numpy as np
from numpy.typing import NDArray
from pydantic import Field
from zcu_tools.analysis.readout_chain.pulsed import fit_readout_chain_x180_t1
from zcu_tools.analysis.readout_chain.stats import ReadoutChainSums
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.experiment import (
    DataMeta,
    Experiment,
    GroupedAxesSpec,
    GroupedLoadData,
    RunSpec,
    VariableAxisSpec,
)
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import Pulse, PulseReadout, SweepCfg, TimelineBuilder

from zcu_lab.v2.chain.cycle import (
    acquire_readout_chain,
    append_readout_chain_cycle,
)
from zcu_lab.v2.chain.figures import (
    draw_pulsed_chain_fit,
    format_chain_value,
)
from zcu_lab.v2.chain.report import (
    FittedValueReport,
    PulsedChainAnalysis,
)
from zcu_lab.v2.chain.storage import (
    ChainTimeResult,
    chain_stat_variables,
    load_chain_statistics,
)
from zcu_lab.v2.chain.t1_wait import T1Sampling, add_t1_wait_sweep

_TITLE = "Readout-chain X180 T1"
_DELAY_LABEL = "Relaxation delay (µs)"


@dataclass(frozen=True)
class ReadoutChainX180T1Result(ChainTimeResult):
    """Actual delays (points,), sums (points, 49), and integer counts (points,)."""

    times: Annotated[NDArray[np.float64], DataMeta("Time", unit="us")]
    """Swept wait after the X180 module, after hardware rounding, in µs."""
    sums: Annotated[NDArray[np.float64], DataMeta("sums", dims=("Time", "Statistic"))]
    """Normalized IQ statistic sums, or NaNs at points without a completed round."""
    block_counts: Annotated[
        NDArray[np.int64], DataMeta("block_counts", dims=("Time",), unit="count")
    ]
    """Number of read pairs contributing to the per-block terms."""
    pair_counts: Annotated[
        NDArray[np.int64], DataMeta("pair_counts", dims=("Time",), unit="count")
    ]
    """Number of adjacent pairs of blocks contributing to the across-block terms."""


class ReadoutChainX180T1Analysis(PulsedChainAnalysis):
    """X180 relaxation and transition estimates with standard errors, without plot data."""

    t1_us: FittedValueReport
    """Lifetime in µs of the dominant excited-population decay."""
    flip_probability: FittedValueReport
    """Fraction of g/e states exchanged by X180."""
    leakage_to_f: FittedValueReport | None
    """Fraction of initial g states sent to f at zero delay, or None without f or zero delay."""


class ReadoutChainX180T1Cfg(ConfigBase):
    """Calibrated X180 and readout modules, relaxation delay sweep, and acquisition counts."""

    pi_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Pi Pulse", description="Calibrated π rotation before each read pair."
        ),
    ]
    readout: Annotated[
        PulseReadout.Cfg,
        FieldMeta(
            label="Readout",
            description="Single-tone readout repeated twice per segment.",
        ),
    ]
    delay: Annotated[
        SweepCfg,
        FieldMeta(
            label="Relaxation delay",
            unit="µs",
            description="Sweep the wait between the π pulse and readout.",
        ),
    ]
    sampling: Annotated[
        T1Sampling,
        FieldMeta(
            label="Sampling",
            description="Use linear spacing or concentrate points early in the decay.",
        ),
    ] = "linear"
    reps: Annotated[
        int,
        Field(gt=0),
        FieldMeta(
            label="Reps",
            unit="count",
            description="Number of eight-segment cycles per point per round.",
        ),
    ]
    rounds: Annotated[
        int,
        Field(gt=0),
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Number of software acquisition rounds.",
        ),
    ] = 1


def _restore_result(
    data: GroupedLoadData[ReadoutChainX180T1Cfg],
) -> ReadoutChainX180T1Result:
    """Restore the delays and three datasets, rejecting mismatched sweep axes."""
    times, statistics = load_chain_statistics(data)
    return ReadoutChainX180T1Result(
        times, statistics.sums, statistics.block_counts, statistics.pair_counts
    )


class ReadoutChainX180T1Exp(
    Experiment[ReadoutChainX180T1Result, ReadoutChainX180T1Cfg]
):
    """Drive X180 before each wait and read pair, returning sufficient statistics without raw IQ."""

    _NATIVE_V3: ClassVar[
        GroupedAxesSpec[ReadoutChainX180T1Result, ReadoutChainX180T1Cfg]
    ] = GroupedAxesSpec(
        variables=chain_stat_variables(
            VariableAxisSpec(field_name="times", label="Time", unit="s", scale=1e-6)
        ),
        result_type=ReadoutChainX180T1Result,
        cfg_type=ReadoutChainX180T1Cfg,
        cfg_schema_version="2.0",
        tag="chain/x180_t1",
        result_builder=_restore_result,
        labber_layout="independent",
    )

    RUN_SPEC: ClassVar[RunSpec[ReadoutChainX180T1Result, ReadoutChainX180T1Cfg]] = (
        RunSpec(
            tag=_NATIVE_V3.tag,
            result_type=ReadoutChainX180T1Result,
            cfg_type=ReadoutChainX180T1Cfg,
            cfg_schema_version=_NATIVE_V3.cfg_schema_version,
            labber_layout="independent",
            labber_variables=("sums", "block_counts", "pair_counts"),
            native_v3=_NATIVE_V3,
        )
    )

    def run(
        self, cfg: ReadoutChainX180T1Cfg, /, *, context: RunContext
    ) -> ReadoutChainX180T1Result:
        """Sweep the wait after X180 in eight pulse–wait–read–read segments per cycle.

        Add phase offsets 0°, 0°, 180°, 180° twice per cycle. Show read-pair
        correlation each round and retain the actual delays and normalized
        statistics of completed rounds. Timing and acquisition errors propagate.
        """
        # 1. Quantize the delays and use that axis for acquisition and the live plot.
        builder = TimelineBuilder(
            context.soccfg, reps=cfg.reps, relax_delay=0.0, reps_innermost=True
        )
        sweep = add_t1_wait_sweep(
            builder, cfg.delay, sampling=cfg.sampling, soccfg=context.soccfg
        )
        _, ax = context.plots.subplots(num="measurement", figsize=(12, 9))
        ax.set(title=_TITLE, xlabel=_DELAY_LABEL, ylabel="Read-pair correlation")

        # 2. Start the swept wait after X180; then make two identical reads.
        def drive_and_wait(phase_deg: float) -> None:
            builder.emit(
                Pulse("pi_pulse", cfg.pi_pulse, phase=cfg.pi_pulse.phase + phase_deg)
            )
            builder.delay_by_timeline()
            sweep.append_wait()

        append_readout_chain_cycle(
            builder, PulseReadout("readout", cfg.readout), drive_and_wait
        )

        # 3. Normalize against the first cycle and accumulate read-pair statistics.
        statistics = acquire_readout_chain(
            builder.build(),
            sweep.delays_us,
            readout_ch=cfg.readout.ro_ch,
            rounds=cfg.rounds,
            context=context,
            ax=ax,
        )
        return ReadoutChainX180T1Result(
            sweep.delays_us,
            statistics.sums,
            statistics.block_counts,
            statistics.pair_counts,
        )

    def analyze(
        self,
        source: RunRecord[ReadoutChainX180T1Cfg, ReadoutChainX180T1Result],
        options: None,
        *,
        plots: Plots,
    ) -> ReadoutChainX180T1Analysis:
        """Fit T1, X180 flip probability and any zero-wait leakage from saved sums.

        Analysis needs no cfg or options. Invalid input and numerical failures
        propagate; nonconvergence alone still returns estimates and status.
        """
        del options
        # 1. Infer the driven relaxation curve without a hardware context.
        data = source.result
        fit = fit_readout_chain_x180_t1(
            data.times, ReadoutChainSums(data.sums, data.block_counts, data.pair_counts)
        )
        report = ReadoutChainX180T1Analysis.model_validate(fit)

        # 2. Show ground-origin probabilities, keeping fractions in the report.
        t1, flip, leakage = report.t1_us, report.flip_probability, report.leakage_to_f
        lines = [
            f"T1 = {format_chain_value(t1.estimate, t1.stderr, 'µs')}",
            f"X180 flip probability = {format_chain_value(100 * flip.estimate, 100 * flip.stderr, '%')}",
        ]
        if leakage is not None:
            percent = format_chain_value(
                100 * leakage.estimate, 100 * leakage.stderr, "%"
            )
            lines.append(f"X180 leakage to f = {percent}")
        fig, ax = plots.subplots(num="fit", figsize=(12, 9), layout="constrained")
        ax.set(title=_TITLE, xlabel=_DELAY_LABEL)
        draw_pulsed_chain_fit(ax, fit, lines)
        fig.show()
        return report
