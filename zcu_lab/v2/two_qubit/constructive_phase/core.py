"""Find the relative phase at which the two CZ drives add up most strongly."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from textwrap import fill
from typing import Annotated, ClassVar, Self

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from numpy.typing import NDArray
from pydantic import Field, model_validator
from qick import QickConfig
from zcu_tools.analysis.fitting.phase_modulation import (
    PhaseModulationFit,
    fit_phase_modulation,
)
from zcu_tools.analysis.fitting.quality import FitQuality
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.experiment import (
    DataMeta,
    Experiment,
    GroupedAxesSpec,
    GroupedLoadData,
    ReadoutClassesSpec,
    RunSpec,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
)
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.v2.runtime import Schedule, SignalBuffer, run_acquire_reduced
from zcu_tools.experiment.v2.utils.populations import can_correct_readout
from zcu_tools.experiment.v2.utils.round_zcu import sweep2array
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import (
    CZGate,
    Pulse,
    Reset,
    SweepCfg,
    TimelineBuilder,
    TimelineProgramV2,
)
from zcu_tools.program.v2.modules import (
    ConstWaveformCfg,
    FlatTopWaveformCfg,
    MuxReadout,
)
from zcu_tools.program.v2.read_axes import product_sums

from zcu_lab.v2.support import live_heatmap
from zcu_lab.v2.support.paired_counts import validate_classified_tones
from zcu_lab.v2.support.rabi_duration import RabiRate, ReturnData, fit_duration_rates

from .._phase_persistence import phase_labber_variables
from .._rabi_scan import RabiScanResult
from .._readout import MuxResetCfg, PairStats, select_pair_tones
from .._target_state import (
    TargetState,
    return_fit_errors,
    return_outcome,
    return_population,
)
from .._value_text import with_error


@dataclass(frozen=True)
class ConstructivePhaseResult(RabiScanResult):
    """Relative phases in degrees, actual durations in µs and (P, D, C1, C2) counts.

    coordinates is Qubit2 minus Qubit1 drive phase. The last two stats axes are
    the saved terminal classes for Qubit1 and Qubit2. Unmeasured points are NaN. Counts are
    float64 totals, not normalized probabilities.
    """

    coordinates: Annotated[
        NDArray[np.float64],
        DataMeta(
            "Qubit2 relative to Qubit1 phase", dims=("Drive coordinate",), unit="deg"
        ),
    ]


@dataclass(frozen=True)
class ConstructivePhaseOptions:
    """readout_correction undoes readout errors when both qubits have a 3×3 matrix."""

    readout_correction: Annotated[bool, FieldMeta(label="Readout correction")] = True


@dataclass(frozen=True)
class ConstructivePhaseAnalysis:
    """Phase of the fastest oscillation (degrees), failure reason and fit quality.

    relative_phase_deg is Qubit2 minus Qubit1 drive phase, given in the turn
    nearest the middle of the scan. It is None when the fit cannot find it; reason
    then says why. interference_quality describes the rate² fit.
    """

    relative_phase_deg: float | None
    reason: str | None
    interference_quality: FitQuality | None


class ConstructivePhaseCfg(ConfigBase):
    """Optional reset, target state, two-line drive, double Xπ, terminal readout.

    The scan sets Qubit2's drive phase to Qubit1's plus relative_phase and gives
    both drives the same duration; the gate keeps its other settings. Both
    envelopes need an editable length, so an Arb waveform fails in Run. The tone
    indices address the full readout, of which only those two tones are played.
    Each qubit needs a linear, circle, or centroid3 classifier.
    """

    reset: Annotated[
        MuxResetCfg | None,
        FieldMeta(
            label="Reset",
            description="Select a preparation reset or herald filter before each shot; leave blank to omit it.",
        ),
    ] = None
    x180_qubit1: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit1 Xπ",
            description="Rabi-calibrated Qubit1 flip for preparation and before readout.",
        ),
    ]
    x180_qubit2: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit2 Xπ",
            description="Rabi-calibrated Qubit2 flip for preparation and before readout.",
        ),
    ]
    gate: Annotated[
        CZGate.Cfg,
        FieldMeta(
            label="Gate",
            description="Play both CZ pulses together at the scanned duration and relative phase.",
        ),
    ]
    readout: Annotated[
        MuxReadout.Cfg,
        FieldMeta(
            label="Mux readout",
            description="Enter the full mux module used after the double Xπ, with a classifier for each qubit.",
        ),
    ]
    qubit1_tone: Annotated[
        int,
        FieldMeta(
            label="Qubit1 tone index",
            description="Zero-based Qubit1 position in the full mux readout.",
        ),
    ]
    qubit2_tone: Annotated[
        int,
        FieldMeta(
            label="Qubit2 tone index",
            description="Zero-based Qubit2 position in the full mux readout.",
        ),
    ]
    target_state: Annotated[
        TargetState,
        FieldMeta(
            label="Target state",
            description="Select the state of Qubit1, then Qubit2, whose transition the drive should address.",
        ),
    ] = "ee"
    relative_phase: Annotated[
        SweepCfg,
        FieldMeta(
            label="Qubit2 relative to Qubit1 drive phase",
            unit="deg",
            description="Enter the sweep of Qubit2's drive phase minus Qubit1's.",
        ),
    ]
    duration: Annotated[
        SweepCfg,
        FieldMeta(
            label="Common waveform envelope duration",
            unit="µs",
            description="Enter the sweep of both drives' total envelope length, including any rise and fall.",
        ),
    ]
    reps: Annotated[
        int,
        FieldMeta(
            label="Reps",
            unit="count",
            description="Enter attempted shots per phase and duration in one round.",
        ),
    ] = Field(gt=0)
    rounds: Annotated[
        int,
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Enter how many times to repeat the whole scan.",
        ),
    ] = Field(default=1, gt=0)
    relax_delay: Annotated[
        float,
        FieldMeta(
            label="Relaxation wait",
            unit="µs",
            decimals=3,
            description="Enter the wait after each shot before the next preparation.",
        ),
    ]

    @model_validator(mode="after")
    def validate_pair(self) -> Self:
        """Require both calibrated tones, each drive on its Xπ generator and positive durations."""
        validate_classified_tones(self.readout, self.qubit1_tone, self.qubit2_tone)
        # A herald condition on a third tone cannot be read; report it before Run.
        select_pair_tones(self.readout, self.reset, self.qubit1_tone, self.qubit2_tone)
        if (
            self.gate.pulse_qubit1.ch != self.x180_qubit1.ch
            or self.gate.pulse_qubit2.ch != self.x180_qubit2.ch
        ):
            raise ValueError("Each drive must use its qubit's calibrated Xπ generator")
        if np.any(sweep2array(self.duration) <= 0):
            raise ValueError("Drive durations must be positive")
        return self


def restore_result(
    data: GroupedLoadData[ConstructivePhaseCfg],
) -> ConstructivePhaseResult:
    """Restore summed counts with their phase and duration axes from a native file.

    Files without sums or saved readout classes raise ValueError. The loaded data is not
    changed and no raw IQ is reconstructed.
    """
    sums = data.variable("sums")
    return ConstructivePhaseResult(
        coordinates=sums.axes[3].astype(np.float64),
        durations=sums.axes[2].astype(np.float64),
        stats=PairStats(
            sums.z, classes=data.run_values.readout_classes("stats.classes")
        ),
    )


def _label_map(fig: Figure, ax: Axes, target: TargetState, *, corrected: bool) -> None:
    """Label the return map that Run and Analyze share; ax already holds its image."""
    qubit1, qubit2 = return_outcome(target)
    fig.colorbar(ax.images[0], ax=ax, label=f"P({qubit1},{qubit2}) after double Xπ")
    ax.set_ylabel("Common waveform envelope duration (µs)")
    ax.grid(False)
    if corrected:
        ax.set_title("Readout corrected", loc="right", fontsize=12)


def _label_phase_axis(ax: Axes) -> None:
    ax.set_xlabel("Qubit2 relative to Qubit1 drive phase (deg)")
    # Prefer ticks at 45 deg and its simple fractions.
    ax.xaxis.set_major_locator(MaxNLocator(nbins=9, steps=[1, 1.5, 3, 4.5, 9, 10]))


def _build_program(
    cfg: ConstructivePhaseCfg,
    readout_cfg: MuxReadout.Cfg,
    reset_cfg: MuxResetCfg | None,
    duration: float | None,
    soccfg: QickConfig,
) -> TimelineProgramV2:
    """Compile reset if set → target state → drive → double Xπ → readout.

    The relative phase is scanned in hardware. duration (µs) fixes the envelope
    length of both drives; None scans cfg.duration in hardware inside every phase.
    readout_cfg and reset_cfg must hold only the two qubits' tones.
    """
    builder = TimelineBuilder(soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay)
    phase = builder.add_sweep("relative_phase", cfg.relative_phase)
    length = (
        builder.add_sweep("duration", cfg.duration) if duration is None else duration
    )
    x180_qubit1 = Pulse("x180_qubit1", cfg.x180_qubit1)
    x180_qubit2 = Pulse("x180_qubit2", cfg.x180_qubit2)
    readout = MuxReadout("readout", readout_cfg)
    if reset_cfg is not None:
        builder.emit(Reset("reset", reset_cfg, terminal=readout))

    # Flip each qubit that the target state has in e.
    builder.fork("default", into=["prepare_qubit1", "prepare_qubit2"])
    if cfg.target_state[0] == "e":
        builder.emit(x180_qubit1, timeline="prepare_qubit1")
    if cfg.target_state[1] == "e":
        builder.emit(x180_qubit2, timeline="prepare_qubit2")
    builder.join("prepare_qubit1", "prepare_qubit2", into="default")

    # Drive both lines together; Qubit1 is the phase reference.
    reference = cfg.gate.pulse_qubit1
    builder.fork("default", into=["drive_qubit1", "drive_qubit2"])
    builder.emit(
        Pulse("drive_qubit1", reference, length=length),
        timeline="drive_qubit1",
    )
    builder.emit(
        Pulse(
            "drive_qubit2",
            cfg.gate.pulse_qubit2,
            length=length,
            phase=float(reference.phase) + phase,
        ),
        timeline="drive_qubit2",
    )
    builder.join("drive_qubit1", "drive_qubit2", into="default")

    # Start both contrast flips together and read after the longer one.
    builder.fork("default", into=["contrast_qubit1", "contrast_qubit2"])
    builder.emit(x180_qubit1, timeline="contrast_qubit1")
    builder.emit(x180_qubit2, timeline="contrast_qubit2")
    builder.join("contrast_qubit1", "contrast_qubit2", into="default")
    builder.emit(readout, tag="terminal")
    return builder.build()


_NATIVE_V3: GroupedAxesSpec[ConstructivePhaseResult, ConstructivePhaseCfg] = (
    GroupedAxesSpec(
        variables=(
            VariableSpec(
                variable="sums",
                axes=(
                    VariableAxisSpec.generated_arange(label="terminal_qubit2", unit=""),
                    VariableAxisSpec.generated_arange(label="terminal_qubit1", unit=""),
                    VariableAxisSpec(
                        label="Drive duration",
                        unit="s",
                        field_name="durations",
                        scale=1e-6,
                    ),
                    VariableAxisSpec(
                        label="Qubit2 relative to Qubit1 phase",
                        unit="deg",
                        field_name="coordinates",
                        scale=1.0,
                    ),
                ),
                z=VariableZSpec(
                    field_name="stats.sums",
                    label="Terminal class counts",
                    unit="",
                    dtype=np.float64,
                ),
            ),
        ),
        result_type=ConstructivePhaseResult,
        cfg_type=ConstructivePhaseCfg,
        run_values=(ReadoutClassesSpec(field_name="stats.classes"),),
        cfg_schema_version="7.2",
        tag="two_qubit/constructive_phase",
        result_builder=restore_result,
    )
)


class ConstructivePhaseExp(Experiment[ConstructivePhaseResult, ConstructivePhaseCfg]):
    """Scan the drives' relative phase and duration for one target state."""

    RUN_SPEC: ClassVar[RunSpec[ConstructivePhaseResult, ConstructivePhaseCfg]] = (
        RunSpec(
            tag="two_qubit/constructive_phase",
            result_type=ConstructivePhaseResult,
            cfg_type=ConstructivePhaseCfg,
            cfg_schema_version="7.2",
            native_v3=_NATIVE_V3,
            labber_builder=partial(phase_labber_variables, _NATIVE_V3),
        )
    )

    def run(
        self, config: ConstructivePhaseCfg, *, context: RunContext
    ) -> ConstructivePhaseResult:
        """Acquire reset if set → target state → two-line drive → double Xπ → readout.

        Each repetition scans the phase in hardware. Constant and flat-top drives
        also scan the duration there, inside every phase. Other envelopes must be
        resampled for each length, so their durations are acquired one by one.
        Return unnormalized counts of the completed rounds.
        """
        # 1. Plan both axes and keep only the two qubits' tones.
        phases = sweep2array(config.relative_phase)
        durations = sweep2array(
            config.duration,
            "time",
            {"soccfg": context.soccfg, "gen_ch": config.gate.pulse_qubit1.ch},
        )
        readout_cfg, reset_cfg = select_pair_tones(
            config.readout, config.reset, config.qubit1_tone, config.qubit2_tone
        )
        hardware_duration = all(
            isinstance(pulse.waveform, (ConstWaveformCfg, FlatTopWaveformCfg))
            for pulse in (config.gate.pulse_qubit1, config.gate.pulse_qubit2)
        )

        # 2. Show the return probability over both axes.
        fig, ax = context.plots.subplots(
            num="measurement", figsize=(12, 9), layout="constrained"
        )
        fig.suptitle(f"Constructive phase · Target {config.target_state}", fontsize=15)
        heatmap = live_heatmap(ax, cmap="viridis")
        heatmap.set(phases, durations, np.full((len(phases), len(durations)), np.nan))
        _label_map(fig, ax, config.target_state, corrected=False)
        _label_phase_axis(ax)
        fig.show()

        @context.plots.on_plot_thread
        def update_view(stats: PairStats) -> tuple[Artist, ...]:
            returned, _ = return_population(stats, config.target_state)
            note = "Readout corrected" if can_correct_readout(stats) else ""
            ax.set_title(note, loc="right", fontsize=12)
            heatmap.set(phases, durations, returned)
            return (fig,)

        def build(duration: float | None) -> TimelineProgramV2:
            return _build_program(
                config, readout_cfg, reset_cfg, duration, context.soccfg
            )

        first_duration = None if hardware_duration else float(durations[0])
        first = build(first_duration)
        reducer = product_sums(first, PairStats.axes)

        def stats(sums: NDArray[np.float64]) -> PairStats:
            ordered = sums if hardware_duration else sums.swapaxes(0, 1)
            return PairStats(ordered, classes=reducer.classes)

        shape = (len(phases), len(durations))
        buffer = SignalBuffer(
            (*(shape if hardware_duration else shape[::-1]), *reducer.feature_shape),
            dtype=np.float64,
            on_update=lambda sums: update_view(stats(sums)),
        )
        with Schedule(buffer, scope=context.scope) as sched:
            if hardware_duration:
                run_acquire_reduced(
                    sched, first, context.soc, reducer=reducer, rounds=config.rounds
                )
            else:
                for duration, step in sched.scan("duration", durations.tolist()):
                    prog = first if duration == first_duration else build(duration)
                    run_acquire_reduced(
                        step, prog, context.soc, reducer=reducer, rounds=config.rounds
                    )
        return ConstructivePhaseResult(phases, durations, stats(buffer.array))

    def analyze(
        self,
        source: RunRecord[ConstructivePhaseCfg, ConstructivePhaseResult],
        options: ConstructivePhaseOptions,
        *,
        plots: Plots,
    ) -> ConstructivePhaseAnalysis:
        """Fit the oscillation rate at each phase, then the phase of the fastest one.

        rate² = A + B cosφ + C sinφ gives the fastest phase. A phase whose duration
        trace is incomplete, or whose rate is below 1 / duration span, has no rate
        and is left out. If no phase can be found, the figure keeps the map and the
        fitted rates and gives the reason. A missing cfg or mismatched count axes
        raise ValueError. Nothing is written back.
        """
        cfg, result = source.cfg, source.result
        if cfg is None:
            raise ValueError("Constructive phase analysis requires the saved cfg")
        stats = result.stats
        if stats.shape[:-2] != (cfg.relative_phase.expts, cfg.duration.expts):
            raise ValueError(
                "Constructive phase counts must have phase × duration scan axes"
            )
        phases = result.coordinates

        # 1. Undo readout errors using the two saved matrices.
        correct = options.readout_correction
        returned, _ = return_population(stats, cfg.target_state, correct=correct)
        corrected = correct and can_correct_readout(stats)
        shots = stats.count.sum(axis=(-2, -1))
        rates = fit_duration_rates(
            result.durations,
            ReturnData(
                values=returned,
                complete=np.isfinite(shots) & (shots > 0),
                errors=return_fit_errors(stats, cfg.target_state, correct=corrected),
            ),
        )

        # 2. Fit the interference of the two drives through the phases with a rate.
        values = np.array([np.nan if r.rate is None else r.rate for r in rates])
        resolved = np.isfinite(values)
        fit = fit_phase_modulation(phases[resolved], values[resolved] ** 2)
        fastest, reason = None, None
        if fit.prediction is None:
            reason = _failure_reason(fit, phases, rates)
        else:
            maximum = fit.prediction.maximum_phase_deg
            middle = (phases[0] + phases[-1]) / 2
            fastest = float(maximum + 360 * np.round((middle - maximum) / 360))

        # 3. Draw the Live map above the rates.
        fig, _ = plots.subplots(
            2,
            1,
            num="constructive_phase",
            sharex=True,
            figsize=(12, 9),
            layout="constrained",
            gridspec_kw={"height_ratios": (1.7, 1)},
        )
        top, bottom = fig.axes
        live_heatmap(top, cmap="viridis").set(phases, result.durations, returned)
        _label_map(fig, top, cfg.target_state, corrected=corrected)
        _label_phase_axis(bottom)
        bottom.set_ylabel("Oscillation rate (MHz)")
        bottom.errorbar(
            phases,
            values,
            yerr=[np.nan if r.uncertainty is None else r.uncertainty for r in rates],
            fmt="s-" if fastest is None else "s",
            color="C1",
            markersize=4,
            linewidth=0.9,
            capsize=2,
            label="Fitted rate ± fit SE",
        )
        if fastest is None or fit.phase_error_deg is None:
            answer = fill(f"No fastest phase: {reason}", width=105)
        else:
            _draw_interference(bottom, fit, phases, fastest)
            for ax in (top, bottom):
                ax.axvline(fastest, color="C3", ls="--", label="Fastest phase")
            answer = f"Fastest phase = {with_error(fastest, fit.phase_error_deg)} deg"
            if fit.fit_quality is not None and fit.fit_quality.r2 is not None:
                answer += f" · R² = {fit.fit_quality.r2:.3f}"
        # Keep the map edge to edge; widen it only for a marker outside the scan.
        left, right = top.images[0].get_extent()[:2]
        if fastest is not None:
            margin = 0.01 * abs(right - left)
            left, right = min(left, fastest - margin), max(right, fastest + margin)
        bottom.set_xlim(left, right)
        fig.suptitle(
            f"Constructive phase · Target {cfg.target_state}\n{answer}", fontsize=15
        )
        fig.legend(
            *bottom.get_legend_handles_labels(), loc="outside lower center", ncols=3
        )
        return ConstructivePhaseAnalysis(fastest, reason, fit.fit_quality)


def _failure_reason(
    fit: PhaseModulationFit, phases: NDArray[np.float64], rates: tuple[RabiRate, ...]
) -> str:
    """Add how many phases have no rate, and why the first of them has none."""
    missing = [
        (phase, rate.reason)
        for phase, rate in zip(phases, rates, strict=True)
        if rate.rate is None
    ]
    if not missing:
        return f"{fit.reason}"
    phase, why = missing[0]
    return (
        f"{fit.reason}. {len(missing)} of {len(rates)} phases have no rate; "
        f"at {phase:g} deg: {why}"
    )


def _draw_interference(
    ax: Axes, fit: PhaseModulationFit, phases: NDArray[np.float64], fastest: float
) -> None:
    """Draw the fitted rate over the scan, extended to the fastest phase if needed."""
    if fit.prediction is None:
        raise ValueError("The interference fit has no curve")
    grid = np.linspace(min(phases.min(), fastest), max(phases.max(), fastest), 721)
    # The curve covers one turn; the scan may lie in another one.
    squared = np.interp(
        grid, fit.prediction.phase_degrees, fit.prediction.squared_rates, period=360
    )
    # Noise can push the fitted minimum of rate² below zero; leave a gap there.
    rate = np.sqrt(np.where(squared >= 0, squared, np.nan))
    ax.plot(grid, rate, "k-", label="Interference fit")
