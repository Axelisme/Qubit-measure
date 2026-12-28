"""Measure length Rabi from consecutive read pairs without reset."""

from dataclasses import dataclass
from typing import Annotated, ClassVar

import numpy as np
from numpy.typing import NDArray
from pydantic import Field
from zcu_tools.analysis.readout_chain.pulsed import fit_readout_chain_len_rabi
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

_TITLE = "Readout-chain length Rabi"
_LENGTH_LABEL = "Pulse length (µs)"


@dataclass(frozen=True)
class ReadoutChainLenRabiResult(ChainTimeResult):
    """Actual lengths (points,), sums (points, 49), and integer counts (points,)."""

    lengths: Annotated[NDArray[np.float64], DataMeta("Length", unit="us")]
    """Total drive duration in µs after hardware rounding."""
    sums: Annotated[NDArray[np.float64], DataMeta("sums", dims=("Length", "Statistic"))]
    """Normalized IQ statistics, or NaNs at points without a completed round."""
    block_counts: Annotated[
        NDArray[np.int64], DataMeta("block_counts", dims=("Length",), unit="count")
    ]
    """Number of read pairs contributing to the per-block terms."""
    pair_counts: Annotated[
        NDArray[np.int64], DataMeta("pair_counts", dims=("Length",), unit="count")
    ]
    """Number of adjacent pairs of blocks contributing to the across-block terms."""


class ReadoutChainLenRabiAnalysis(PulsedChainAnalysis):
    """Length Rabi calibration and diagnostics, excluding plot data."""

    pi_len_us: FittedValueReport
    """Total π pulse length and standard error, both in µs."""
    pi2_len_us: FittedValueReport
    """Total π/2 pulse length and standard error, both in µs."""
    rabi_freq_mhz: FittedValueReport
    """Rabi oscillation frequency and standard error, both in MHz."""


class ReadoutChainLenRabiCfg(ConfigBase):
    """Drive and single-tone readout modules, length sweep, and acquisition counts."""

    qub_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(label="Rabi Pulse", description="Drive at fixed frequency and gain."),
    ]
    readout: Annotated[
        PulseReadout.Cfg,
        FieldMeta(
            label="Readout",
            description="Single-tone readout repeated after each drive.",
        ),
    ]
    length: Annotated[
        SweepCfg,
        FieldMeta(
            label="Pulse length",
            unit="µs",
            description="Sweep the drive-pulse length while its gain and carrier stay fixed.",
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
    data: GroupedLoadData[ReadoutChainLenRabiCfg],
) -> ReadoutChainLenRabiResult:
    """Restore actual lengths and the three aligned datasets or reject mismatched axes."""
    lengths, statistics = load_chain_statistics(data)
    return ReadoutChainLenRabiResult(
        lengths, statistics.sums, statistics.block_counts, statistics.pair_counts
    )


class ReadoutChainLenRabiExp(
    Experiment[ReadoutChainLenRabiResult, ReadoutChainLenRabiCfg]
):
    """Sweep drive length and infer transition probabilities without retaining raw IQ."""

    _NATIVE_V3: ClassVar[
        GroupedAxesSpec[ReadoutChainLenRabiResult, ReadoutChainLenRabiCfg]
    ] = GroupedAxesSpec(
        variables=chain_stat_variables(
            VariableAxisSpec(field_name="lengths", label="Length", unit="s", scale=1e-6)
        ),
        result_type=ReadoutChainLenRabiResult,
        cfg_type=ReadoutChainLenRabiCfg,
        cfg_schema_version="2.0",
        tag="chain/len_rabi",
        result_builder=_restore_result,
        labber_layout="independent",
    )

    RUN_SPEC: ClassVar[RunSpec[ReadoutChainLenRabiResult, ReadoutChainLenRabiCfg]] = (
        RunSpec(
            tag=_NATIVE_V3.tag,
            result_type=ReadoutChainLenRabiResult,
            cfg_type=ReadoutChainLenRabiCfg,
            cfg_schema_version=_NATIVE_V3.cfg_schema_version,
            labber_layout="independent",
            labber_variables=("sums", "block_counts", "pair_counts"),
            native_v3=_NATIVE_V3,
        )
    )

    def run(
        self, cfg: ReadoutChainLenRabiCfg, /, *, context: RunContext
    ) -> ReadoutChainLenRabiResult:
        """Sweep length in cycles of eight drive–read–read segments without a reset.

        Alternate the drive phase by 0°, 0°, 180°, 180°, twice per cycle.
        Show read-pair correlation each round. Return the actual lengths and
        normalized statistics from completed rounds. Raise ValueError for drive
        shapes other than const or flat_top; acquisition errors propagate.
        """
        # 1. Only pulses whose duration can sweep on the FPGA use this sequence.
        if cfg.qub_pulse.waveform.style not in {"const", "flat_top"}:
            raise ValueError(
                "Readout-chain length Rabi only supports const and flat_top drive "
                "waveforms. Use the ordinary length Rabi for other waveforms."
            )
        _, ax = context.plots.subplots(num="measurement", figsize=(12, 9))
        ax.set(title=_TITLE, xlabel=_LENGTH_LABEL, ylabel="Read-pair correlation")

        # 2. Play a length-swept pulse before each pair of identical reads.
        builder = TimelineBuilder(
            context.soccfg, reps=cfg.reps, relax_delay=0.0, reps_innermost=True
        )
        length = builder.add_sweep("length", cfg.length)
        readout = PulseReadout("readout", cfg.readout)
        drives = {
            offset: Pulse(
                "qub_pulse",
                cfg.qub_pulse,
                length=length,
                phase=cfg.qub_pulse.phase + offset,
            )
            for offset in (0.0, 180.0)
        }

        def drive(phase_deg: float) -> None:
            builder.emit(drives[phase_deg])
            builder.delay_by_timeline()

        append_readout_chain_cycle(builder, readout, drive)
        program = builder.build()
        # QICK reports total_length including the fixed flat_top ramps.
        total_length = program.get_pulse_param(
            drives[0.0].pulse_name(program), "total_length", as_array=True
        )
        lengths = np.atleast_1d(np.asarray(total_length, dtype=np.float64))

        # 3. Normalize against the first cycle and accumulate the read-pair statistics.
        statistics = acquire_readout_chain(
            program,
            lengths,
            readout_ch=cfg.readout.ro_ch,
            rounds=cfg.rounds,
            context=context,
            ax=ax,
        )
        return ReadoutChainLenRabiResult(
            lengths, statistics.sums, statistics.block_counts, statistics.pair_counts
        )

    def analyze(
        self,
        source: RunRecord[ReadoutChainLenRabiCfg, ReadoutChainLenRabiResult],
        options: None,
        *,
        plots: Plots,
    ) -> ReadoutChainLenRabiAnalysis:
        """Fit π and π/2 lengths, even without a source cfg.

        Mark both estimates with ±1 standard error on the g-origin transition plot.
        Analysis has no options. Invalid input or a numerical failure propagates.
        A fit that stops without convergence still reports estimates and status.
        """
        del options
        # 1. Fit the saved statistics, without requiring a hardware context.
        data = source.result
        fit = fit_readout_chain_len_rabi(
            data.lengths,
            ReadoutChainSums(data.sums, data.block_counts, data.pair_counts),
        )
        report = ReadoutChainLenRabiAnalysis.model_validate(fit)

        # 2. Compare the measured transition probabilities with the fitted Rabi curve.
        fig, ax = plots.subplots(num="fit", figsize=(12, 9), layout="constrained")
        ax.set(title=_TITLE, xlabel=_LENGTH_LABEL)
        markers = draw_rabi_markers(ax, fit.pi_len_us, fit.pi2_len_us)
        draw_pulsed_chain_fit(
            ax,
            fit,
            [
                f"π length = {format_chain_value(report.pi_len_us.estimate, report.pi_len_us.stderr, 'µs')}",
                f"π/2 length = {format_chain_value(report.pi2_len_us.estimate, report.pi2_len_us.stderr, 'µs')}",
                f"Rabi frequency = {format_chain_value(report.rabi_freq_mhz.estimate, report.rabi_freq_mhz.stderr, 'MHz')}",
            ],
            marker_handles=markers,
        )
        fig.show()
        return report
