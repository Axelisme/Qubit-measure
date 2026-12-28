"""Measure Ramsey coherence from consecutive read pairs without reset."""

from dataclasses import dataclass
from typing import Annotated, ClassVar

import numpy as np
from numpy.typing import NDArray
from pydantic import AliasChoices, Field
from zcu_tools.analysis.readout_chain.pulsed import fit_readout_chain_ramsey
from zcu_tools.analysis.readout_chain.stats import ReadoutChainSums
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.experiment import (
    DataMeta,
    Experiment,
    GroupedAxesSpec,
    GroupedLoadData,
    RunSpec,
    RunValueSpec,
    VariableAxisSpec,
)
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.v2.utils.round_zcu import sweep2array
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import Delay, Pulse, PulseReadout, SweepCfg, TimelineBuilder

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
from zcu_lab.v2.support.detune import actual_detune

_TITLE = "Readout-chain Ramsey"
_DELAY_LABEL = "Free-evolution delay (µs)"


@dataclass(frozen=True)
class ReadoutChainT2RamseyResult(ChainTimeResult):
    """Actual delays (points,), sums (points, 49), counts (points,), and phase ramp."""

    times: Annotated[NDArray[np.float64], DataMeta("Time", unit="us")]
    """Free-evolution delays in µs after hardware rounding."""
    sums: Annotated[NDArray[np.float64], DataMeta("sums", dims=("Time", "Statistic"))]
    """Normalized IQ statistics, or NaNs at points without a completed round."""
    block_counts: Annotated[
        NDArray[np.int64], DataMeta("block_counts", dims=("Time",), unit="count")
    ]
    """Number of read pairs contributing to the per-block terms."""
    pair_counts: Annotated[
        NDArray[np.int64], DataMeta("pair_counts", dims=("Time",), unit="count")
    ]
    """Number of adjacent pairs of blocks contributing to the across-block terms."""
    true_activate_detune: Annotated[
        float | None, DataMeta("Actual detune", dims=(), unit="MHz")
    ]
    """Actual phase-ramp frequency in MHz after hardware rounding, or None if unknown."""


class ReadoutChainT2RamseyAnalysis(PulsedChainAnalysis):
    """Ramsey lifetime, fringe frequency and fit diagnostics, excluding plot data."""

    t2r_us: FittedValueReport = Field(
        validation_alias=AliasChoices("t2r_us", "t2_star_us")
    )
    """Free-evolution coherence time T2* in µs, with its standard error."""
    fringe_mhz: FittedValueReport
    """Positive fringe frequency including the phase ramp, with its error in MHz."""


class ReadoutChainT2RamseyCfg(ConfigBase):
    """Fixed π/2 and single-tone readout modules, delay, phase ramp and acquisition counts."""

    pi2_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="π/2 pulse",
            description="Use this calibrated pulse for both rotations.",
        ),
    ]
    readout: Annotated[
        PulseReadout.Cfg,
        FieldMeta(
            label="Readout",
            description="Repeat this single-tone readout after each Ramsey operation.",
        ),
    ]
    delay: Annotated[
        SweepCfg,
        FieldMeta(
            label="Free-evolution delay",
            unit="µs",
            description="Sweep the wait between the two π/2 pulses.",
        ),
    ]
    detune: Annotated[
        float,
        FieldMeta(
            label="Phase ramp",
            unit="MHz",
            description="Advance the last pulse phase by this frequency times the delay, in turns.",
        ),
    ] = 0.0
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
    data: GroupedLoadData[ReadoutChainT2RamseyCfg],
) -> ReadoutChainT2RamseyResult:
    """Restore the shared delay axis, statistics and saved phase-ramp frequency."""
    times, stats = load_chain_statistics(data)
    return ReadoutChainT2RamseyResult(
        times,
        stats.sums,
        stats.block_counts,
        stats.pair_counts,
        data.run_values.nullable_scalar("true_activate_detune"),
    )


class ReadoutChainT2RamseyExp(
    Experiment[ReadoutChainT2RamseyResult, ReadoutChainT2RamseyCfg]
):
    """Sweep free evolution and infer coherence without retaining raw IQ."""

    _NATIVE_V3: ClassVar[
        GroupedAxesSpec[ReadoutChainT2RamseyResult, ReadoutChainT2RamseyCfg]
    ] = GroupedAxesSpec(
        variables=chain_stat_variables(
            VariableAxisSpec(field_name="times", label="Time", unit="s", scale=1e-6)
        ),
        run_values=(
            RunValueSpec(
                field_name="true_activate_detune",
                wire_name="true_activate_detune",
                unit="Hz",
                scale=1e6,
                allow_unknown=True,
            ),
        ),
        result_type=ReadoutChainT2RamseyResult,
        cfg_type=ReadoutChainT2RamseyCfg,
        cfg_schema_version="2.0",
        tag="chain/t2ramsey",
        result_builder=_restore_result,
        labber_layout="independent",
    )

    RUN_SPEC: ClassVar[RunSpec[ReadoutChainT2RamseyResult, ReadoutChainT2RamseyCfg]] = (
        RunSpec(
            tag=_NATIVE_V3.tag,
            result_type=ReadoutChainT2RamseyResult,
            cfg_type=ReadoutChainT2RamseyCfg,
            cfg_schema_version=_NATIVE_V3.cfg_schema_version,
            labber_layout="independent",
            labber_variables=("sums", "block_counts", "pair_counts"),
            native_v3=_NATIVE_V3,
        )
    )

    def run(
        self, cfg: ReadoutChainT2RamseyCfg, /, *, context: RunContext
    ) -> ReadoutChainT2RamseyResult:
        """Sweep π/2–wait–π/2 followed by two identical reads, eight segments per cycle.

        Add 0°, 0°, 180°, 180° twice to both drive phases and ramp the second
        phase with delay at fixed carrier. Return hardware-rounded delays and
        phase-ramp frequency, and normalized statistics from completed rounds.
        """
        # 1. Quantize the delay and phase sweep and label the live correlation.
        times = sweep2array(cfg.delay, "time", {"soccfg": context.soccfg})
        true_detune = actual_detune(
            cfg.delay,
            detune=cfg.detune,
            gen_ch=cfg.pi2_pulse.ch,
            soccfg=context.soccfg,
            time_scaler=1.0,
        )
        _, ax = context.plots.subplots(num="measurement", figsize=(12, 9))
        ax.set(title=_TITLE, xlabel=_DELAY_LABEL, ylabel="Read-pair correlation")

        # 2. Apply the phase-ramped Ramsey pair before each pair of reads.
        builder = TimelineBuilder(
            context.soccfg, reps=cfg.reps, relax_delay=0.0, reps_innermost=True
        )
        delay = builder.add_sweep("delay", cfg.delay)
        ramp = 360 * cfg.detune * delay
        readout = PulseReadout("readout", cfg.readout)

        def ramsey(phase_offset: float) -> None:
            """Emit one Ramsey operation and advance to the end of its second pulse."""
            phase = cfg.pi2_pulse.phase + phase_offset
            builder.emit(Pulse("pi2_pulse1", cfg.pi2_pulse, phase=phase))
            builder.emit(Delay("t2_delay", delay=delay))
            builder.delay_by_timeline()
            builder.emit(Pulse("pi2_pulse2", cfg.pi2_pulse, phase=phase + ramp))
            builder.delay_by_timeline()

        append_readout_chain_cycle(builder, readout, ramsey)

        # 3. Accumulate normalized read pairs and retain the ramp used for writeback.
        stats = acquire_readout_chain(
            builder.build(),
            times,
            readout_ch=cfg.readout.ro_ch,
            rounds=cfg.rounds,
            context=context,
            ax=ax,
        )
        return ReadoutChainT2RamseyResult(
            times,
            stats.sums,
            stats.block_counts,
            stats.pair_counts,
            true_detune if np.isfinite(true_detune) else None,
        )

    def analyze(
        self,
        source: RunRecord[ReadoutChainT2RamseyCfg, ReadoutChainT2RamseyResult],
        options: None,
        *,
        plots: Plots,
    ) -> ReadoutChainT2RamseyAnalysis:
        """Fit T2* (µs) and the observed fringe (MHz) and plot g-origin transitions.

        Analysis needs neither cfg nor phase-ramp metadata and has no options.
        Invalid inputs and numerical failures propagate; a nonconverged fit
        still reports its latest estimates and standard errors.
        """
        del options
        # 1. Fit the coherence envelope and fringe from the saved sums.
        data = source.result
        fit = fit_readout_chain_ramsey(
            data.times, ReadoutChainSums(data.sums, data.block_counts, data.pair_counts)
        )
        report = ReadoutChainT2RamseyAnalysis.model_validate(fit)

        # 2. Compare the fitted transitions with the measured probabilities.
        fig, ax = plots.subplots(num="fit", figsize=(12, 9), layout="constrained")
        ax.set(title=_TITLE, xlabel=_DELAY_LABEL)
        draw_pulsed_chain_fit(
            ax,
            fit,
            [
                f"T2* = {format_chain_value(report.t2r_us.estimate, report.t2r_us.stderr, 'µs')}",
                f"Fringe frequency = {format_chain_value(report.fringe_mhz.estimate, report.fringe_mhz.stderr, 'MHz')}",
            ],
        )
        fig.show()
        return report
