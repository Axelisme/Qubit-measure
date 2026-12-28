from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated, ClassVar

import numpy as np
from numpy.typing import NDArray
from pydantic.dataclasses import dataclass as pydantic_dataclass
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.datafile import Variable
from zcu_tools.experiment import BaseResult, DataMeta, Experiment, RunSpec
from zcu_tools.experiment.axes_spec import (
    GroupedAxesSpec,
    GroupedLoadData,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
)
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.run_values import ReadoutClassesSpec
from zcu_tools.experiment.v2.runtime import run_acquire_reduced
from zcu_tools.experiment.v2.runtime.schedule import Schedule, SignalBuffer
from zcu_tools.experiment.v2.utils.populations import (
    can_correct_readout,
    estimate_population,
)
from zcu_tools.experiment.v2.utils.round_zcu import sweep2array
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import (
    Pulse,
    PulseReadout,
    Readout,
    Reset,
    SweepCfg,
    TimelineBuilder,
    TimelineProgramV2,
)
from zcu_tools.program.v2.read_axes import Classify, ProductSums, product_sums
from zcu_tools.utils.process import minus_background

from zcu_lab.v2.support import live_heatmap
from zcu_lab.v2.support.resonance import get_resonance_freq


class AcStarkStats(ProductSums):
    """Final readout counts by Stark gain, probe frequency and readout class."""

    state = Classify("readout")


@dataclass(frozen=True)
class AcStarkResult(BaseResult):
    """Rounded gains (a.u.), frequencies (MHz) and labelled counts.

    Counts sum over shots and completed rounds. Unmeasured points stay NaN.
    """

    gains: Annotated[NDArray[np.float64], DataMeta("Stark Pulse Gain", unit="a.u.")]
    freqs: Annotated[NDArray[np.float64], DataMeta("Frequency", unit="MHz")]
    stats: Annotated[
        AcStarkStats,
        DataMeta(
            "Class counts",
            dims=("Stark Pulse Gain", "Frequency", "Readout class"),
            unit="count",
        ),
    ]


@pydantic_dataclass(frozen=True, config={"arbitrary_types_allowed": True})
class AcStarkAnalyzeOptions:
    chi: float
    kappa: float
    cutoff: float | None = None


@pydantic_dataclass(frozen=True, config={"arbitrary_types_allowed": True})
class AcStarkPlotOptions:
    ac_coeff: float
    cutoff: float | None = None


@dataclass(frozen=True)
class AcStarkAnalysis:
    ac_stark_coeff: float


class AcStarkCfg(ConfigBase):
    reset: Annotated[
        Reset.Cfg | None,
        FieldMeta(
            label="Reset",
            description="Select the reset module applied before preparation, or leave empty to skip reset.",
        ),
    ] = None
    init_pulse: Annotated[
        Pulse.Cfg | None,
        FieldMeta(
            label="Initial preparation pulse",
            description="Select the pulse applied before the probe, or leave empty to omit it.",
        ),
    ] = None
    stark_pulse1: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Cavity Stark tone",
            description="Enter the cavity drive that overlaps qubit spectroscopy, with its gain swept.",
        ),
    ]
    stark_pulse2: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit probe tone",
            description="Enter the qubit spectroscopy pulse whose RF frequency is swept.",
        ),
    ]
    readout: Annotated[
        PulseReadout.Cfg,
        FieldMeta(
            label="Readout",
            description="Enter the readout module applied at the end of the shot.",
        ),
    ]
    gain: Annotated[
        SweepCfg,
        FieldMeta(
            label="Cavity Stark gain",
            unit="a.u.",
            description="Set the Stark-tone gain sweep in a.u.; points are equally spaced in gain².",
        ),
    ]
    freq: Annotated[
        SweepCfg,
        FieldMeta(
            label="Qubit probe RF frequency",
            unit="MHz",
            description="Set the qubit spectroscopy RF sweep in MHz during the cavity Stark tone.",
        ),
    ]
    reps: Annotated[
        int,
        FieldMeta(
            label="Reps", unit="count", description="Number of repetitions per round."
        ),
    ]
    rounds: Annotated[
        int,
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Number of software acquisition rounds.",
        ),
    ] = 1
    relax_delay: Annotated[
        float,
        FieldMeta(
            label="Relax delay",
            unit="µs",
            decimals=3,
            description="Relaxation delay after each repetition.",
        ),
    ]


def restore_ac_stark(data: GroupedLoadData[AcStarkCfg]) -> AcStarkResult:
    """Restore the gain/frequency grid and labelled counts from a native file."""
    counts = data.variable("counts")
    classes = data.run_values.readout_classes("stats.classes")
    return AcStarkResult(
        counts.axes[2], counts.axes[1], AcStarkStats(counts.z, classes=classes)
    )


_NATIVE_V3 = GroupedAxesSpec(
    variables=(
        VariableSpec(
            variable="counts",
            axes=(
                VariableAxisSpec.generated_arange(label="Population", unit="None"),
                VariableAxisSpec(
                    field_name="freqs", label="Frequency", unit="Hz", scale=1e6
                ),
                VariableAxisSpec(
                    field_name="gains", label="Stark Pulse Gain", unit="a.u."
                ),
            ),
            z=VariableZSpec("stats.sums", label="Counts", unit="shots"),
        ),
    ),
    run_values=(ReadoutClassesSpec(field_name="stats.classes"),),
    result_type=AcStarkResult,
    cfg_type=AcStarkCfg,
    cfg_schema_version="4.0",
    tag="singleshot/ac_stark",
    result_builder=restore_ac_stark,
)


def _labber_variables(result: AcStarkResult) -> Mapping[str, Variable]:
    # Labber uses numeric class indices, not the Native string coordinate.
    (counts,) = _NATIVE_V3.variables
    return {"counts": counts.variable_from_result(result, context=_NATIVE_V3.tag)}


class AcStarkExp(Experiment[AcStarkResult, AcStarkCfg]):
    Options: ClassVar[type[AcStarkAnalyzeOptions]] = AcStarkAnalyzeOptions

    RUN_SPEC: ClassVar[RunSpec[AcStarkResult, AcStarkCfg]] = RunSpec(
        tag=_NATIVE_V3.tag,
        result_type=AcStarkResult,
        cfg_type=AcStarkCfg,
        cfg_schema_version=_NATIVE_V3.cfg_schema_version,
        native_v3=_NATIVE_V3,
        labber_builder=_labber_variables,
    )

    def run(
        self,
        cfg: AcStarkCfg,
        *,
        context: RunContext,
    ) -> AcStarkResult:
        """Measure the qubit resonance under a variable cavity Stark tone.

        After optional reset and initialization, launch stark_pulse1 without
        waiting for it to finish, play the frequency-swept stark_pulse2 qubit
        probe, then read out. Pulse lengths and delays in cfg set the overlap.
        Scan cavity gain on the host, uniformly in gain squared before
        hardware rounding, and probe frequency on the board.

        Return rounded gains and frequencies with one count column per class
        of the pulse readout. Missing or unusable classification raises
        ValueError before acquisition.
        """

        # 1. Prepare the probe grid and a gain grid spaced in drive intensity.
        soc, soccfg = context.soc, context.soccfg
        cfg = deepcopy(cfg)

        gain_sweep = cfg.gain

        freqs = sweep2array(
            cfg.freq,
            "freq",
            {"soccfg": soccfg, "gen_ch": cfg.stark_pulse2.ch},
        )
        gains = np.sqrt(
            np.linspace(gain_sweep.start**2, gain_sweep.stop**2, gain_sweep.expts)
        )
        gains = sweep2array(
            gains,
            "gain",
            {"soccfg": soccfg, "gen_ch": cfg.stark_pulse1.ch},
            allow_array=True,
        )

        def build_program(gain: float) -> TimelineProgramV2:
            """Overlap the cavity tone with the frequency-swept qubit probe."""
            builder = TimelineBuilder(
                soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay
            )
            freq = builder.add_sweep("freq", cfg.freq)
            if cfg.reset is not None:
                builder.emit(Reset("reset", cfg.reset))
            builder.emit(Pulse("init_pulse", cfg.init_pulse))
            builder.fork("default", into="stark")
            builder.emit(
                Pulse("stark_pulse1", cfg.stark_pulse1, gain=gain), timeline="stark"
            )
            builder.emit(Pulse("stark_pulse2", cfg.stark_pulse2, freq=freq))
            builder.emit(Readout("readout", cfg.readout))
            return builder.build()

        # 2. Cavity gain does not change the readout path or its classifier.
        first_gain = float(gains[0])
        first_program = build_program(first_gain)
        reducer = product_sums(first_program, AcStarkStats.axes)
        labels = reducer.classes[0].labels
        figure, _ = context.plots.subplots(
            ncols=len(labels),
            num="measurement",
            figsize=(11, 4),
            layout="constrained",
        )
        figure.suptitle("Single-shot AC Stark scan")
        heatmaps = []
        for state, ax in zip(labels, figure.axes, strict=True):
            ax.set(
                xlabel="Cavity Stark gain (a.u.)",
                ylabel="Qubit probe RF frequency (MHz)",
                title=f"P({_display_label(state)})",
            )
            ax.grid(False)
            ax.set_facecolor("0.9")
            heatmaps.append(live_heatmap(ax, uniform=False))
            figure.colorbar(ax.images[0], ax=ax)

        @context.plots.on_plot_thread
        def plot_fn(counts: NDArray[np.float64]):
            """Display the classified probability maps."""
            totals = counts.sum(axis=-1, keepdims=True)
            populations = counts / np.where(totals > 0, totals, np.nan)
            return tuple(
                artist
                for i, heatmap in enumerate(heatmaps)
                for artist in heatmap.set(gains, freqs, populations[..., i])
            )

        figure.show()

        buffer = SignalBuffer(
            (len(gains), len(freqs), *reducer.feature_shape),
            dtype=np.float64,
            on_update=plot_fn,
        )
        # 3. Acquire overlapping cavity and qubit probes across the gain grid.
        with Schedule(buffer, scope=context.scope) as sched:
            for gain, step in sched.scan("resonator gain", gains.tolist()):
                program = first_program if gain == first_gain else build_program(gain)
                run_acquire_reduced(
                    step, program, soc, reducer=reducer, rounds=cfg.rounds
                )

        stats = AcStarkStats(buffer.array, classes=reducer.classes)
        return AcStarkResult(gains=gains, freqs=freqs, stats=stats)

    def analyze(
        self,
        source: RunRecord[AcStarkCfg, AcStarkResult],
        options: AcStarkAnalyzeOptions,
        *,
        plots: Plots,
    ) -> AcStarkAnalysis:
        """Find the resonance from g/e contrast and return photons per gain squared.

        Readout correction uses the table stored with source.result.stats, not
        source.cfg. Options supply chi and kappa (MHz) and an exclusive gain cutoff.
        Publish class maps and the fit to plots.
        """
        result = source.result
        chi, kappa = options.chi, options.kappa
        gains, populations, corrected = _populations(result, options.cutoff)
        freqs = result.freqs
        contrast = (
            np.abs(minus_background(populations["g"]))
            + np.abs(minus_background(populations["e"]))
        ) / 2
        s_gains, s_freqs = get_resonance_freq(gains, freqs, contrast)
        gains2 = gains**2
        dense_gain2 = np.linspace(float(gains2.min()), float(gains2.max()), 250)
        slope, intercept = np.polyfit(s_gains**2, s_freqs, 1)
        deviations = s_freqs - s_freqs.mean()
        total = float(deviations @ deviations)
        residuals = s_freqs - (slope * s_gains**2 + intercept)
        r2 = (
            "unavailable"
            if total == 0.0
            else f"{1 - (residuals @ residuals) / total:.3g}"
        )
        eta = kappa**2 / (kappa**2 + chi**2)
        ac_coeff = abs(slope) / (2 * eta * chi)

        # 3. Preserve the live coordinates, then show the line used for calibration.
        _plot_populations(
            plots,
            gains,
            freqs,
            populations,
            xlabel="Cavity Stark gain (a.u.)",
            corrected=corrected,
        )
        fig, ax = plots.subplots(num="fit", layout="constrained")
        heatmap = live_heatmap(ax, uniform=False)
        (image,) = heatmap.set(gains2, freqs, contrast)
        ax.grid(False)
        fig.colorbar(image, ax=ax, label="Baseline-subtracted g/e probability contrast")
        ax.plot(
            s_gains**2,
            s_freqs,
            "o",
            markersize=4,
            color="black",
            label="Extracted resonances",
        )
        ax.plot(
            dense_gain2,
            slope * dense_gain2 + intercept,
            color="tab:orange",
            label="Linear Stark fit",
        )
        correction = " · Readout corrected" if corrected else ""
        ax.set(
            title=f"AC Stark resonance shift{correction}\n"
            f"Photon calibration = {ac_coeff:.3g} photons / gain² · R² = {r2}",
            xlabel="Squared cavity Stark gain (a.u.²)",
            ylabel="Qubit probe RF frequency (MHz)",
            xlim=(float(gains2.min()), float(gains2.max())),
            ylim=(float(freqs.min()), float(freqs.max())),
        )
        ax.legend(loc="upper left")

        # 4. Return the photon-number calibration for later analysis.
        return AcStarkAnalysis(ac_stark_coeff=float(ac_coeff))

    def plot(
        self,
        source: RunRecord[AcStarkCfg, AcStarkResult],
        options: AcStarkPlotOptions,
        *,
        plots: Plots,
    ) -> None:
        """Plot the saved class maps against calibrated photon number and MHz.

        Options supply photons per gain squared and an exclusive gain cutoff.
        Correction uses the table saved with the counts even if cfg is absent.
        """
        result = source.result
        gains, populations, corrected = _populations(result, options.cutoff)
        _plot_populations(
            plots,
            options.ac_coeff * gains**2,
            result.freqs,
            populations,
            xlabel="Mean cavity photon number (count)",
            corrected=corrected,
        )


def _populations(
    result: AcStarkResult, cutoff: float | None
) -> tuple[NDArray[np.float64], dict[str, NDArray[np.float64]], bool]:
    gains, stats = result.gains, result.stats
    if cutoff is not None:
        keep = gains < cutoff
        gains = gains[keep]
        stats = AcStarkStats(stats.sums[keep], classes=stats.classes)
    populations, _ = estimate_population(stats.state)
    corrected = can_correct_readout(stats)
    # Preserve the AC Stark map and fit's historical probability clipping.
    if corrected:
        populations = np.clip(populations, 0.0, 1.0)
    by_class = dict(
        zip(stats.state.labels, np.moveaxis(populations, -1, 0), strict=True)
    )
    return gains, by_class, corrected


def _display_label(state: str) -> str:
    return "Other" if state == "other" else state


def _plot_populations(
    plots: Plots,
    coordinates: NDArray[np.float64],
    freqs: NDArray[np.float64],
    populations: Mapping[str, NDArray[np.float64]],
    *,
    xlabel: str,
    corrected: bool,
) -> None:
    """Show each recorded class against drive gain or calibrated photon number."""
    fig, _ = plots.subplots(
        num="populations",
        ncols=len(populations),
        figsize=(11, 4),
        layout="constrained",
    )
    correction = " · Readout corrected" if corrected else ""
    fig.suptitle(f"Single-shot AC Stark scan · Populations{correction}")
    for ax, (state, values) in zip(fig.axes, populations.items(), strict=True):
        ax.set(
            title=f"P({_display_label(state)})",
            xlabel=xlabel,
            ylabel="Qubit probe RF frequency (MHz)",
        )
        ax.grid(False)
        ax.set_facecolor("0.9")
        (image,) = live_heatmap(ax, uniform=False).set(coordinates, freqs, values)
        fig.colorbar(image, ax=ax)
