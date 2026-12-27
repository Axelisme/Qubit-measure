"""Find the CZ drive's resonance frequency and the length of one full turn."""

from __future__ import annotations

from dataclasses import dataclass
from textwrap import fill
from typing import Annotated, ClassVar, Literal, Self

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray
from pydantic import Field, model_validator
from qick import QickConfig
from zcu_tools.analysis.failure import AnalysisFailed
from zcu_tools.analysis.fitting import compute_fit_quality
from zcu_tools.analysis.fitting.quality import FitQuality
from zcu_tools.analysis.fitting.spectrum import (
    NoPeakCandidate,
    SpectrumFit,
    SpectrumFitOptions,
    fit_spectrum,
)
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
from zcu_tools.experiment.v2.runtime import (
    RunOptions,
    Schedule,
    SignalBuffer,
    run_acquire_reduced,
)
from zcu_tools.experiment.v2.utils.round_zcu import sweep2array
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import (
    Classify,
    CZGate,
    Pulse,
    Reset,
    SweepCfg,
    TimelineBuilder,
    TimelineProgramV2,
    shot_sums,
)
from zcu_tools.program.v2.modules import (
    ConstWaveformCfg,
    FlatTopWaveformCfg,
    MuxReadout,
)

from zcu_lab.v2.support import live_heatmap
from zcu_lab.v2.support.paired_counts import (
    joint_covariance,
    joint_populations,
    outcome_fit_errors,
    qubit_confusions,
    validate_qubit_tones,
)
from zcu_lab.v2.support.rabi_duration import (
    RabiRate,
    ReturnData,
    cosine,
    fit_duration_rates,
)

from .._rabi_scan import RabiScanResult
from .._readout import MuxResetCfg, select_pair_tones
from .._target_state import TargetState, return_outcome
from .._value_text import with_error


@dataclass(frozen=True)
class ChevronResult(RabiScanResult):
    """Common drive frequencies in MHz, played durations in µs and (F, D, 3, 3) counts.

    The last two sums axes are terminal Qubit1 and Qubit2 g/e/Other. Unmeasured
    points are NaN. Counts are float64 totals, not normalized probabilities.
    """


@dataclass(frozen=True)
class ChevronOptions:
    """How to undo readout errors and fit the oscillation at the resonance.

    readout_correction acts when both qubits have a 3×3 matrix. decay lets the
    oscillation shrink exponentially; turn it off for a scan too short to show that.
    fit_phase frees the oscillation's phase at zero length; False makes the return
    complete there. Free it for flat-top pulses, whose ramps turn the state less than
    their length suggests.
    """

    readout_correction: Annotated[bool, FieldMeta(label="Readout correction")] = True
    decay: Annotated[bool, FieldMeta(label="Fit decay envelope")] = True
    fit_phase: Annotated[bool, FieldMeta(label="Fit phase offset")] = False


@dataclass(frozen=True)
class ChevronAnalysis:
    """Resonance frequency, length of one full turn and their fit standard errors.

    full_turn_us is the total envelope length that turns the state through 360°,
    back to where it started. A value that could not be found is None with its error, and
    reason says why. Without a resonance there is no full turn either.
    resonance_quality describes the dip fit, oscillation_quality the cosine fit.
    """

    resonance_mhz: float | None = None
    resonance_error_mhz: float | None = None
    full_turn_us: float | None = None
    full_turn_error_us: float | None = None
    reason: str | None = None
    resonance_quality: FitQuality | None = None
    oscillation_quality: FitQuality | None = None


class ChevronCfg(ConfigBase):
    """Optional reset, target state, two-line drive, double Xπ, terminal readout.

    The scan gives both drives the same frequency and duration; the gate keeps its
    gains, phases and other settings. Both envelopes need an editable length, so an
    Arb waveform fails in Run. The tone indices address the full readout, of which
    only those two tones are played. Qubit1/Qubit2 require circle classifiers with
    radii from GE Post.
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
            description="Play both CZ pulses together at the scanned frequency and duration.",
        ),
    ]
    readout: Annotated[
        MuxReadout.Cfg,
        FieldMeta(
            label="Mux readout",
            description="Enter the full mux module used after the double Xπ, with GE Post circle radii for both qubits.",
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
    frequency: Annotated[
        SweepCfg,
        FieldMeta(
            label="Common CZ drive frequency",
            unit="MHz",
            description="Enter the sweep of the RF frequency that both drives share.",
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
            description="Enter attempted shots per frequency and duration in one round.",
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
        validate_qubit_tones(self.readout, self.qubit1_tone, self.qubit2_tone)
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


def restore_result(data: GroupedLoadData[ChevronCfg]) -> ChevronResult:
    """Restore summed counts with their frequency and duration axes from a native file.

    Files without the sums variable raise ValueError. The loaded data is not
    changed and no raw IQ is reconstructed.
    """
    sums = data.variable("sums")
    return ChevronResult(
        coordinates=sums.axes[3].astype(np.float64),
        durations=sums.axes[2].astype(np.float64),
        sums=sums.z.astype(np.float64),
    )


def _return_label(target: TargetState) -> str:
    """Name the joint probability that reads as an unchanged target state."""
    qubit1, qubit2 = ("ge"[state] for state in return_outcome(target))
    return f"P({qubit1},{qubit2})"


def _build_program(
    cfg: ChevronCfg,
    readout_cfg: MuxReadout.Cfg,
    reset_cfg: MuxResetCfg | None,
    duration: float | None,
    soccfg: QickConfig,
) -> TimelineProgramV2:
    """Compile reset if set → target state → drive → double Xπ → readout.

    The frequency is scanned in hardware. duration (µs) fixes the envelope length
    of both drives; None scans cfg.duration in hardware inside every frequency.
    readout_cfg and reset_cfg must hold only the two qubits' tones.
    """
    builder = TimelineBuilder(soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay)
    frequency = builder.add_sweep("frequency", cfg.frequency)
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

    # Drive both lines together at the scanned frequency and length.
    builder.fork("default", into=["drive_qubit1", "drive_qubit2"])
    for name, pulse in (
        ("drive_qubit1", cfg.gate.pulse_qubit1),
        ("drive_qubit2", cfg.gate.pulse_qubit2),
    ):
        builder.emit(Pulse(name, pulse, length=length, freq=frequency), timeline=name)
    builder.join("drive_qubit1", "drive_qubit2", into="default")

    # Start both contrast flips together and read after the longer one.
    builder.fork("default", into=["contrast_qubit1", "contrast_qubit2"])
    builder.emit(x180_qubit1, timeline="contrast_qubit1")
    builder.emit(x180_qubit2, timeline="contrast_qubit2")
    builder.join("contrast_qubit1", "contrast_qubit2", into="default")
    builder.emit(readout, tag="terminal")
    return builder.build()


class ChevronExp(Experiment[ChevronResult, ChevronCfg]):
    """Scan the drives' common frequency and duration for one target state."""

    AXES_SPEC: ClassVar[GroupedAxesSpec[ChevronResult, ChevronCfg]] = GroupedAxesSpec(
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
                        label="Common drive frequency",
                        unit="Hz",
                        field_name="coordinates",
                        scale=1e6,
                    ),
                ),
                z=VariableZSpec(
                    field_name="sums",
                    label="Terminal class counts",
                    unit="",
                    dtype=np.float64,
                ),
            ),
        ),
        result_type=ChevronResult,
        cfg_type=ChevronCfg,
        # ADR-0063: Files without target_state restore as ee, which they measured.
        cfg_schema_version="7.1",
        tag="two_qubit/chevron",
        result_builder=restore_result,
    )

    def run(self, config: ChevronCfg, *, context: RunContext) -> ChevronResult:
        """Acquire reset if set → target state → two-line drive → double Xπ → readout.

        Each repetition scans the frequency in hardware. Constant and flat-top drives
        also scan the duration there, inside every frequency. Other envelopes must be
        resampled for each length, so their durations are acquired one by one.
        Return unnormalized counts of the completed rounds.
        """
        # 1. Plan both axes and keep only the two qubits' tones.
        frequencies = sweep2array(config.frequency)
        durations = sweep2array(
            config.duration,
            "time",
            {"soccfg": context.soccfg, "gen_ch": config.gate.pulse_qubit1.ch},
        )
        readout_cfg, reset_cfg = select_pair_tones(
            config.readout, config.reset, config.qubit1_tone, config.qubit2_tone
        )
        confusions = qubit_confusions(
            config.readout, config.qubit1_tone, config.qubit2_tone
        )
        outcome = return_outcome(config.target_state)
        hardware_duration = all(
            isinstance(pulse.waveform, (ConstWaveformCfg, FlatTopWaveformCfg))
            for pulse in (config.gate.pulse_qubit1, config.gate.pulse_qubit2)
        )

        # 2. Show the return probability over both axes.
        fig, ax = context.plots.subplots(
            num="measurement", figsize=(12, 9), layout="constrained"
        )
        fig.suptitle(f"CZ Chevron · Target {config.target_state}", fontsize=15)
        heatmap = live_heatmap(ax, cmap="viridis")
        heatmap.set(
            frequencies, durations, np.full((len(frequencies), len(durations)), np.nan)
        )
        _label_map(fig, ax, config.target_state, colorbar="right")
        _label_frequency_axis(ax)
        if confusions is not None:
            ax.set_title("Readout corrected", loc="right", fontsize=12)
        fig.show()

        @context.plots.on_plot_thread
        def update_view(sums: NDArray[np.float64]) -> tuple[Artist, ...]:
            returned = joint_populations(sums, confusions).probabilities[..., *outcome]
            heatmap.set(
                frequencies, durations, returned if hardware_duration else returned.T
            )
            return (fig,)

        # select_pair_tones put Qubit1 at position 0 and Qubit2 at 1.
        classes = [Classify("terminal", 0), Classify("terminal", 1)]

        # 3. Acquire the whole map at once, or one duration after another.
        if hardware_duration:
            buffer = SignalBuffer(
                (len(frequencies), len(durations), 3, 3),
                dtype=np.float64,
                on_update=update_view,
            )
            with Schedule(buffer, scope=context.scope) as sched:
                prog = _build_program(
                    config, readout_cfg, reset_cfg, None, context.soccfg
                )
                run_acquire_reduced(
                    sched,
                    prog,
                    context.soc,
                    reducer=shot_sums(prog, classes),
                    rounds=config.rounds,
                    options=RunOptions(),
                )
            return ChevronResult(frequencies, durations, buffer.array)
        buffer = SignalBuffer(
            (len(durations), len(frequencies), 3, 3),
            dtype=np.float64,
            on_update=update_view,
        )
        with Schedule(buffer, scope=context.scope) as sched:
            for duration, step in sched.scan("duration", durations.tolist()):
                prog = _build_program(
                    config, readout_cfg, reset_cfg, duration, context.soccfg
                )
                run_acquire_reduced(
                    step,
                    prog,
                    context.soc,
                    reducer=shot_sums(prog, classes),
                    rounds=config.rounds,
                    options=RunOptions(),
                )
        return ChevronResult(frequencies, durations, buffer.array.swapaxes(0, 1))

    def analyze(
        self,
        source: RunRecord[ChevronCfg, ChevronResult],
        options: ChevronOptions,
        *,
        plots: Plots,
    ) -> ChevronAnalysis:
        """Fit the resonance frequency, then the oscillation measured nearest to it.

        The return averaged over all durations dips at the resonance; a Lorentzian
        gives its center. A cosine through the nearest frequency's durations gives
        the length of one full turn. Frequencies that lack a duration are left out.
        If a fit fails, the figure keeps the map and gives the reason. A missing cfg
        or mismatched count axes raise ValueError. Nothing is written back.
        """
        cfg, result = source.cfg, source.result
        if cfg is None:
            raise ValueError("Chevron analysis requires the saved cfg")
        if result.sums.shape != (cfg.frequency.expts, cfg.duration.expts, 3, 3):
            raise ValueError("Chevron counts must be frequency × duration × 3 × 3")
        frequencies, durations = result.coordinates, result.durations

        # 1. Undo readout errors if both matrices exist.
        confusions = (
            qubit_confusions(cfg.readout, cfg.qubit1_tone, cfg.qubit2_tone)
            if options.readout_correction
            else None
        )
        outcome = return_outcome(cfg.target_state)
        selected = np.zeros((1, 3, 3))
        selected[0][outcome] = 1
        returned = joint_populations(result.sums, confusions).probabilities[
            ..., *outcome
        ]
        sem = np.sqrt(joint_covariance(result.sums, confusions, selected)[..., 0, 0])

        # 2. Find the dip of the return averaged over every duration.
        average = returned.mean(axis=1)
        average_sem = np.sqrt((sem**2).sum(axis=1)) / len(durations)
        dip = _fit_resonance(frequencies, average)

        # 3. Fit the oscillation at the complete frequency nearest the resonance.
        row, rate = None, None
        if isinstance(dip, str):
            answer = ChevronAnalysis(reason=dip)
        else:
            distance = np.abs(frequencies - dip.freq)
            # The average is NaN where a duration is missing.
            row = int(np.argmin(np.where(np.isnan(average), np.inf, distance)))
            counts = result.sums[row : row + 1]
            shots = counts.sum(axis=(-2, -1))
            (rate,) = fit_duration_rates(
                durations,
                ReturnData(
                    values=returned[row : row + 1],
                    complete=np.isfinite(shots) & (shots > 0),
                    errors=outcome_fit_errors(counts, confusions, outcome),
                ),
                fit_phase=options.fit_phase,
                decay=options.decay,
            )
            turn, turn_error, reason = _full_turn(
                rate, durations, fit_phase=options.fit_phase
            )
            answer = ChevronAnalysis(
                resonance_mhz=dip.freq,
                resonance_error_mhz=dip.freq_err,
                full_turn_us=turn,
                full_turn_error_us=turn_error,
                reason=reason,
                resonance_quality=compute_fit_quality(
                    dip.observed,
                    dip.fitted,
                    {"center_mhz": dip.freq, "fwhm_mhz": dip.fwhm},
                    np.diag([dip.freq_err**2, dip.fwhm_err**2]),
                ),
                oscillation_quality=rate.quality,
            )

        # 4. Draw the Live map, its average below and the slice beside it.
        fig, _ = plots.subplots(
            2,
            2,
            num="chevron",
            sharex="col",
            sharey="row",
            figsize=(12, 9),
            layout="constrained",
            gridspec_kw={"width_ratios": (2.4, 1), "height_ratios": (2.4, 1)},
        )
        top, side, low, corner = fig.axes
        note = " · Readout corrected" if confusions is not None else ""
        fig.suptitle(
            f"CZ Chevron · Target {cfg.target_state}{note}\n{_headline(answer)}",
            fontsize=15,
        )
        live_heatmap(top, cmap="viridis").set(frequencies, durations, returned)
        # Fitted markers may lie outside the scan; keep the map's own range.
        left, right, bottom, upper = top.images[0].get_extent()
        top.set(xlim=(left, right), ylim=(bottom, upper))
        _label_map(fig, top, cfg.target_state, colorbar="top")
        _label_frequency_axis(low)
        low.set_ylabel(f"Duration-averaged {_return_label(cfg.target_state)}")
        side.set_xlabel(f"{_return_label(cfg.target_state)} after double Xπ")
        side.tick_params(labelbottom=True)
        _draw_average(low, frequencies, average, average_sem, dip)
        if row is None or rate is None:
            side.set_title("No slice without a resonance", fontsize=12)
        else:
            side.set_title(f"Slice at {frequencies[row]:.7g} MHz", fontsize=12)
            _draw_slice(side, durations, returned[row], sem[row], rate)
        if answer.resonance_mhz is not None:
            for ax in (top, low):
                ax.axvline(answer.resonance_mhz, color="C3", ls="--", label="Resonance")
        if answer.full_turn_us is not None:
            for ax in (top, side):
                ax.axhline(
                    answer.full_turn_us, color="C4", ls="--", label="One full turn"
                )
        _draw_legend(corner, (low, side))
        return answer


def _label_map(
    fig: Figure, ax: Axes, target: TargetState, *, colorbar: Literal["right", "top"]
) -> None:
    """Label the return map that Run and Analyze share; ax already holds its image."""
    fig.colorbar(
        ax.images[0],
        ax=ax,
        label=f"{_return_label(target)} after double Xπ",
        location=colorbar,
        aspect=40 if colorbar == "top" else 20,
    )
    ax.set_ylabel("Common waveform envelope duration (µs)")
    ax.grid(False)


def _draw_legend(corner: Axes, panels: tuple[Axes, ...]) -> None:
    """List every line of the panels once in the empty corner of the figure."""
    entries = {
        label: handle
        for ax in panels
        for handle, label in zip(*ax.get_legend_handles_labels(), strict=True)
    }
    corner.axis("off")
    corner.legend(entries.values(), entries.keys(), loc="center")


def _label_frequency_axis(ax: Axes) -> None:
    ax.set_xlabel("Common CZ drive frequency (MHz)")
    ax.ticklabel_format(axis="x", useOffset=False, style="plain")


def _headline(answer: ChevronAnalysis) -> str:
    """Give both values with their fit standard errors, or why one is missing."""
    if answer.resonance_mhz is None or answer.resonance_error_mhz is None:
        return fill(f"No resonance: {answer.reason}", width=105)
    resonance = f"Resonance = {with_error(answer.resonance_mhz, answer.resonance_error_mhz)} MHz"
    if answer.full_turn_us is None or answer.full_turn_error_us is None:
        return resonance + "\n" + fill(f"No full turn: {answer.reason}", width=105)
    turn = f"One full turn = {with_error(answer.full_turn_us, answer.full_turn_error_us)} µs"
    return f"{resonance} · {turn}"


def _fit_resonance(
    frequencies: NDArray[np.float64], average: NDArray[np.float64]
) -> SpectrumFit | str:
    """Fit one Lorentzian dip to the duration-averaged return, or say why not.

    NaN marks a frequency that lacks a duration. The fit describes 1 − average.
    """
    complete = np.isfinite(average)
    if np.count_nonzero(complete) < 6:
        return (
            f"{np.count_nonzero(complete)} of {len(average)} frequencies "
            "have counts at every duration; the fit needs six"
        )
    measured, values = frequencies[complete], average[complete]
    try:
        fit = fit_spectrum(measured, 1 - values, SpectrumFitOptions(), local_peak=True)
    except NoPeakCandidate:
        # The threshold is the typical change between neighboring frequencies, so
        # a coarse scan can fail here with a dip that is clear to the eye.
        return (
            "No dip exceeds the scatter between neighboring frequencies; "
            "try more frequencies or shots"
        )
    except AnalysisFailed:
        # With a candidate and six points, only the optimizer can fail.
        return "The dip fit did not converge"
    if not np.all(np.isfinite((fit.freq, fit.freq_err, fit.fwhm, fit.fwhm_err))):
        return "The dip fit has no finite center or width error"
    if np.argmin(values) in (0, len(values) - 1):
        return "The average return is lowest at the edge of the frequency scan"
    return fit


def _full_turn(
    rate: RabiRate, durations: NDArray[np.float64], *, fit_phase: bool
) -> tuple[float | None, float | None, str | None]:
    """Return the length of one full turn, its standard error (µs) and no reason.

    If there is none, return None twice and the reason. The turn starts where the
    phase is 0° at or near zero length, and ends where it reaches 360°. Ramps delay
    both, so this is not 1 / rate for a flat-top pulse. With decay, the return peaks
    slightly before the turn is full.
    """
    if rate.rate is None or rate.parameters is None or rate.covariance is None:
        return None, None, rate.reason
    _, contrast, frequency, phase = rate.parameters
    if contrast < 0:
        if not fit_phase:
            reason = "The fitted return is lowest at zero length, not complete"
            return None, None, reason
        phase += 180
    # Turns already made at zero length. Ramps make this negative, by less than 3/4;
    # noise can take a pulse without ramps slightly above zero.
    start = (phase / 360 + 0.75) % 1 - 0.75
    length = (1 - start) / frequency
    if not durations[0] <= length <= durations[-1]:
        reason = f"One full turn would take {length:.4g} µs, outside the duration scan"
        return None, None, reason
    # length depends on the fitted frequency and phase.
    slope = np.array([-length / frequency, -1 / (360 * frequency)])
    error = float(np.sqrt(slope @ rate.covariance[2:, 2:] @ slope))
    return length, error, None


def _draw_average(
    ax: Axes,
    frequencies: NDArray[np.float64],
    average: NDArray[np.float64],
    errors: NDArray[np.float64],
    dip: SpectrumFit | str,
) -> None:
    """Draw the duration-averaged return with its Lorentzian, if there is one."""
    fitted = isinstance(dip, SpectrumFit)
    ax.errorbar(
        frequencies,
        average,
        yerr=errors,
        fmt="s" if fitted else "s-",
        color="C1",
        markersize=4,
        linewidth=0.9,
        capsize=2,
        label="Measured ± shot SEM",
    )
    if fitted:
        dense = np.linspace(dip.freqs.min(), dip.freqs.max(), 401)
        ax.plot(dense, 1 - dip.evaluate(dense), "k-", label="Fit")


def _draw_slice(
    ax: Axes,
    durations: NDArray[np.float64],
    returned: NDArray[np.float64],
    errors: NDArray[np.float64],
    rate: RabiRate,
) -> None:
    """Draw one frequency's return against duration (upward) with its cosine, if any."""
    ax.errorbar(
        returned,
        durations,
        xerr=errors,
        fmt="s-" if rate.parameters is None else "s",
        color="C1",
        markersize=3,
        linewidth=0.9,
        capsize=1.5,
        label="Measured ± shot SEM",
    )
    if rate.parameters is not None:
        dense = np.linspace(durations[0], durations[-1], 401)
        decay_time = np.inf if rate.decay_time is None else rate.decay_time
        fitted = cosine(dense, *rate.parameters, decay_time)
        ax.plot(fitted, dense, "k-", label="Fit")
