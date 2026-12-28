"""Measure amplitude Rabi from consecutive read pairs without reset."""

from dataclasses import dataclass
from typing import Annotated, ClassVar

import numpy as np
from numpy.typing import NDArray
from pydantic import Field
from zcu_tools.analysis.readout_chain.pulsed import fit_readout_chain_amp_rabi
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
from zcu_tools.experiment.v2.utils.round_zcu import sweep2array
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import Pulse, PulseReadout, SweepCfg, TimelineBuilder

from zcu_lab.v2.chain.cycle import (
    acquire_readout_chain,
    append_readout_chain_cycle,
)
from zcu_lab.v2.chain.figures import (
    draw_pulsed_chain_fit,
    draw_rabi_markers,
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

_TITLE = "Readout-chain amplitude Rabi"
_GAIN_LABEL = "Pulse gain (a.u.)"


@dataclass(frozen=True)
class ReadoutChainAmpRabiResult(ChainTimeResult):
    """Actual gains (points,), sums (points, 49), and integer counts (points,)."""

    amps: Annotated[NDArray[np.float64], DataMeta("Gain")]
    """Drive gain as a full-scale fraction, after hardware rounding."""
    sums: Annotated[NDArray[np.float64], DataMeta("sums", dims=("Gain", "Statistic"))]
    """Normalized IQ statistics, or NaNs at points without a completed round."""
    block_counts: Annotated[
        NDArray[np.int64], DataMeta("block_counts", dims=("Gain",), unit="count")
    ]
    """Number of read pairs contributing to the per-block terms."""
    pair_counts: Annotated[
        NDArray[np.int64], DataMeta("pair_counts", dims=("Gain",), unit="count")
    ]
    """Number of adjacent pairs of blocks contributing to the across-block terms."""


class ReadoutChainAmpRabiAnalysis(PulsedChainAnalysis):
    """Amplitude Rabi calibration and diagnostics, excluding plot data."""

    pi_gain: FittedValueReport
    """Gain for a π rotation, with standard error in the same units."""
    pi2_gain: FittedValueReport
    """Gain for a π/2 rotation, with standard error in the same units."""


class ReadoutChainAmpRabiCfg(ConfigBase):
    """Drive and single-tone readout modules, gain sweep, and acquisition counts."""

    qub_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Rabi Pulse", description="Drive at fixed frequency and length."
        ),
    ]
    readout: Annotated[
        PulseReadout.Cfg,
        FieldMeta(
            label="Readout",
            description="Single-tone readout repeated after each drive.",
        ),
    ]
    gain: Annotated[
        SweepCfg,
        FieldMeta(
            label="Pulse gain",
            unit="a.u.",
            description="Sweep the pulse gain; 1 is full scale.",
        ),
    ]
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
    data: GroupedLoadData[ReadoutChainAmpRabiCfg],
) -> ReadoutChainAmpRabiResult:
    """Restore actual gains and the three aligned datasets or reject mismatched axes."""
    amps, statistics = load_chain_statistics(data)
    return ReadoutChainAmpRabiResult(
        amps, statistics.sums, statistics.block_counts, statistics.pair_counts
    )


class ReadoutChainAmpRabiExp(
    Experiment[ReadoutChainAmpRabiResult, ReadoutChainAmpRabiCfg]
):
    """Sweep drive gain and infer transition probabilities without retaining raw IQ."""

    _NATIVE_V3: ClassVar[
        GroupedAxesSpec[ReadoutChainAmpRabiResult, ReadoutChainAmpRabiCfg]
    ] = GroupedAxesSpec(
        variables=chain_stat_variables(
            VariableAxisSpec(field_name="amps", label="Gain", unit="")
        ),
        result_type=ReadoutChainAmpRabiResult,
        cfg_type=ReadoutChainAmpRabiCfg,
        cfg_schema_version="2.0",
        tag="chain/amp_rabi",
        result_builder=_restore_result,
        labber_layout="independent",
    )

    RUN_SPEC: ClassVar[RunSpec[ReadoutChainAmpRabiResult, ReadoutChainAmpRabiCfg]] = (
        RunSpec(
            tag=_NATIVE_V3.tag,
            result_type=ReadoutChainAmpRabiResult,
            cfg_type=ReadoutChainAmpRabiCfg,
            cfg_schema_version=_NATIVE_V3.cfg_schema_version,
            labber_layout="independent",
            labber_variables=("sums", "block_counts", "pair_counts"),
            native_v3=_NATIVE_V3,
        )
    )

    def run(
        self, cfg: ReadoutChainAmpRabiCfg, /, *, context: RunContext
    ) -> ReadoutChainAmpRabiResult:
        """Sweep gain in cycles of eight drive–read–read segments without a reset.

        Alternate the drive phase by 0°, 0°, 180°, 180°, twice per cycle.
        Show read-pair correlation each round. Return the actual gains and
        normalized statistics from completed rounds; acquisition errors propagate.
        """
        # 1. Quantize the gain sweep for plotting and analysis.
        gains = sweep2array(
            cfg.gain, "gain", {"soccfg": context.soccfg, "gen_ch": cfg.qub_pulse.ch}
        )
        _, ax = context.plots.subplots(num="measurement", figsize=(12, 9))
        ax.set(title=_TITLE, xlabel=_GAIN_LABEL, ylabel="Read-pair correlation")

        # 2. Play a gain-swept pulse before each pair of identical reads.
        builder = TimelineBuilder(
            context.soccfg, reps=cfg.reps, relax_delay=0.0, reps_innermost=True
        )
        gain = builder.add_sweep("gain", cfg.gain)
        readout = PulseReadout("readout", cfg.readout)

        def drive(phase_deg: float) -> None:
            builder.emit(
                Pulse(
                    "qub_pulse",
                    cfg.qub_pulse,
                    gain=gain,
                    phase=cfg.qub_pulse.phase + phase_deg,
                )
            )
            builder.delay_by_timeline()

        append_readout_chain_cycle(builder, readout, drive)

        # 3. Normalize against the first cycle and accumulate the read-pair statistics.
        statistics = acquire_readout_chain(
            builder.build(),
            gains,
            readout_ch=cfg.readout.ro_ch,
            rounds=cfg.rounds,
            context=context,
            ax=ax,
        )
        return ReadoutChainAmpRabiResult(
            gains, statistics.sums, statistics.block_counts, statistics.pair_counts
        )

    def analyze(
        self,
        source: RunRecord[ReadoutChainAmpRabiCfg, ReadoutChainAmpRabiResult],
        options: None,
        *,
        plots: Plots,
    ) -> ReadoutChainAmpRabiAnalysis:
        """Fit π and π/2 gains, even without a source cfg.

        Mark both estimates with ±1 standard error on the g-origin transition plot.
        Analysis has no options. Invalid input or a numerical failure propagates.
        A fit that stops without convergence still reports estimates and status.
        """
        del options
        # 1. Fit the saved statistics, without requiring a hardware context.
        data = source.result
        fit = fit_readout_chain_amp_rabi(
            data.amps, ReadoutChainSums(data.sums, data.block_counts, data.pair_counts)
        )
        report = ReadoutChainAmpRabiAnalysis.model_validate(fit)

        # 2. Compare the measured transition probabilities with the fitted Rabi curve.
        fig, ax = plots.subplots(num="fit", figsize=(12, 9), layout="constrained")
        ax.set(title=_TITLE, xlabel=_GAIN_LABEL)
        markers = draw_rabi_markers(ax, fit.pi_gain, fit.pi2_gain)
        draw_pulsed_chain_fit(
            ax,
            fit,
            [
                f"π gain = {format_chain_value(report.pi_gain.estimate, report.pi_gain.stderr)}",
                f"π/2 gain = {format_chain_value(report.pi2_gain.estimate, report.pi2_gain.stderr)}",
            ],
            marker_handles=markers,
        )
        fig.show()
        return report
