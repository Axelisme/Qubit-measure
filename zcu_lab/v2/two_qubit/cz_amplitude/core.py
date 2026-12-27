"""Find the gain multiplier at which the CZ drive turns the state through one full turn."""

from __future__ import annotations

from dataclasses import dataclass
from textwrap import fill
from typing import Annotated, ClassVar, Self

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.colors import to_hex
from numpy.typing import NDArray
from pydantic import Field, model_validator
from qick import QickConfig
from zcu_tools.analysis.fitting import FitQuality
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
    TableParam,
    TimelineBuilder,
    TimelineProgramV2,
    shot_sums,
)
from zcu_tools.program.v2.modules import MuxReadout

from zcu_lab.v2.support import live_errorbar
from zcu_lab.v2.support.paired_counts import (
    Confusions,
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

from .._readout import MuxResetCfg, select_pair_tones
from .._target_state import TargetState, return_outcome
from .._value_text import with_error


@dataclass(frozen=True)
class CZAmplitudeResult:
    """Common gain multipliers (Ns,) and terminal counts (Ns, 3, 3).

    The last two sums axes are terminal Qubit1 and Qubit2 g/e/Other. Unmeasured
    points are NaN. Counts are float64 totals, not normalized probabilities.
    """

    scales: NDArray[np.float64]
    sums: NDArray[np.float64]


@dataclass(frozen=True)
class CZAmplitudeOptions:
    """How to undo readout errors and fit the oscillation.

    readout_correction acts when both qubits have a 3×3 matrix. decay lets the
    oscillation shrink exponentially with the multiplier; turn it off for a scan
    too short or too noisy to show that.
    """

    readout_correction: Annotated[bool, FieldMeta(label="Readout correction")] = True
    decay: Annotated[bool, FieldMeta(label="Fit decay envelope")] = True


@dataclass(frozen=True)
class CZAmplitudeAnalysis:
    """Gain multiplier of one full turn, with the cosine it comes from.

    scale multiplies both CZ gains so that the drives turn the state through 360°,
    back to where it started. It is None if the scan does not show that, and reason
    says why. period is the fitted multiplier per turn; it stays even when it lies
    beyond the scan. error is its fit standard error. offset and contrast describe the
    fitted return probability at multiplier 0: offset + contrast.
    """

    scale: float | None = None
    period: float | None = None
    error: float | None = None
    offset: float | None = None
    contrast: float | None = None
    fit_quality: FitQuality | None = None
    reason: str | None = None


class CZAmplitudeCfg(ConfigBase):
    """Optional reset, target state, two-line drive, double Xπ, terminal readout.

    The scan multiplies both CZ gains by one common factor; the gate keeps its
    frequencies, lengths, phases and gain ratio. The tone indices address the full
    readout, of which only those two tones are played. Qubit1/Qubit2 require circle
    classifiers with radii from GE Post.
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
            description="Play both CZ pulses together with their gains times the scanned multiplier.",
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
    scale: Annotated[
        SweepCfg,
        FieldMeta(
            label="Common CZ gain multiplier",
            unit="a.u.",
            description="Enter the sweep of the factor on both CZ gains; 0 is no drive and 1 is the gate as entered.",
        ),
    ]
    reps: Annotated[
        int,
        FieldMeta(
            label="Reps",
            unit="count",
            description="Enter attempted shots per multiplier in one round.",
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
        """Require both calibrated tones, each drive on its Xπ generator and playable gains."""
        validate_qubit_tones(self.readout, self.qubit1_tone, self.qubit2_tone)
        # A herald condition on a third tone cannot be read; report it before Run.
        select_pair_tones(self.readout, self.reset, self.qubit1_tone, self.qubit2_tone)
        if (
            self.gate.pulse_qubit1.ch != self.x180_qubit1.ch
            or self.gate.pulse_qubit2.ch != self.x180_qubit2.ch
        ):
            raise ValueError("Each drive must use its qubit's calibrated Xπ generator")
        scales = sweep2array(self.scale)
        if len(scales) < 2 or scales[0] < 0 or np.any(np.diff(scales) <= 0):
            raise ValueError("Gain multipliers must be nonnegative and increasing")
        gain = max(
            abs(float(pulse.gain))
            for pulse in (self.gate.pulse_qubit1, self.gate.pulse_qubit2)
        )
        # The tolerance admits a stop of exactly 1 / gain after rounding.
        if gain * scales[-1] > 1 + 1e-9:
            raise ValueError(
                f"Gain {gain:.4g} × multiplier {scales[-1]:.4g} exceeds full scale; "
                f"stop at {1 / gain:.4g} or below"
            )
        return self


def restore_result(data: GroupedLoadData[CZAmplitudeCfg]) -> CZAmplitudeResult:
    """Restore summed counts with their gain multiplier axis from a native file.

    Files without the sums variable raise ValueError. The loaded data is not
    changed and no raw IQ is reconstructed.
    """
    sums = data.variable("sums")
    return CZAmplitudeResult(
        scales=sums.axes[2].astype(np.float64), sums=sums.z.astype(np.float64)
    )


def _build_program(
    cfg: CZAmplitudeCfg,
    scales: NDArray[np.float64],
    readout_cfg: MuxReadout.Cfg,
    reset_cfg: MuxResetCfg | None,
    soccfg: QickConfig,
) -> TimelineProgramV2:
    """Compile reset if set → target state → drive → double Xπ → readout.

    scales are the gain multipliers, scanned in hardware. readout_cfg and reset_cfg
    must hold only the two qubits' tones.
    """
    builder = TimelineBuilder(soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay)
    builder.add_loop("scale", len(scales))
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

    # Drive both lines together. A linear gain sweep drops the fraction of its integer
    # step at every point, by a different share on each line; a table does not.
    builder.fork("default", into=["drive_qubit1", "drive_qubit2"])
    for name, pulse in (
        ("drive_qubit1", cfg.gate.pulse_qubit1),
        ("drive_qubit2", cfg.gate.pulse_qubit2),
    ):
        # A stop of 1 / gain can round to just above full scale.
        gains = np.clip(float(pulse.gain) * scales, -1.0, 1.0)
        table = TableParam("scale", gains.tolist())
        builder.emit(Pulse(name, pulse, gain=table), timeline=name)
    builder.join("drive_qubit1", "drive_qubit2", into="default")

    # Start both contrast flips together and read after the longer one.
    builder.fork("default", into=["contrast_qubit1", "contrast_qubit2"])
    builder.emit(x180_qubit1, timeline="contrast_qubit1")
    builder.emit(x180_qubit2, timeline="contrast_qubit2")
    builder.join("contrast_qubit1", "contrast_qubit2", into="default")
    builder.emit(readout, tag="terminal")
    return builder.build()


class CZAmplitudeExp(Experiment[CZAmplitudeResult, CZAmplitudeCfg]):
    """Scan the common gain multiplier of both CZ drives for one target state."""

    AXES_SPEC: ClassVar[GroupedAxesSpec[CZAmplitudeResult, CZAmplitudeCfg]] = (
        GroupedAxesSpec(
            variables=(
                VariableSpec(
                    variable="sums",
                    axes=(
                        VariableAxisSpec.generated_arange(
                            label="terminal_qubit2", unit=""
                        ),
                        VariableAxisSpec.generated_arange(
                            label="terminal_qubit1", unit=""
                        ),
                        VariableAxisSpec(
                            label="Common gain scale", unit="", field_name="scales"
                        ),
                    ),
                    z=VariableZSpec(
                        field_name="sums",
                        label="Joint class counts",
                        unit="",
                        dtype=np.float64,
                    ),
                ),
            ),
            result_type=CZAmplitudeResult,
            cfg_type=CZAmplitudeCfg,
            # ADR-0063: Files without target_state restore as ee, which they measured.
            cfg_schema_version="8.1",
            tag="two_qubit/cz_amplitude",
            result_builder=restore_result,
        )
    )

    def run(self, config: CZAmplitudeCfg, *, context: RunContext) -> CZAmplitudeResult:
        """Acquire reset if set → target state → two-line drive → double Xπ → readout.

        Each repetition scans every multiplier in hardware, so all points gain shots
        together. Return unnormalized counts of the completed rounds.
        """
        # 1. Plan the axis and keep only the two qubits' tones.
        scales = sweep2array(config.scale)
        readout_cfg, reset_cfg = select_pair_tones(
            config.readout, config.reset, config.qubit1_tone, config.qubit2_tone
        )
        confusions = qubit_confusions(
            config.readout, config.qubit1_tone, config.qubit2_tone
        )

        # 2. Show the return probability with its shot error.
        fig, ax = context.plots.subplots(
            num="measurement", figsize=(12, 9), layout="constrained"
        )
        fig.suptitle(
            _title(config.target_state, corrected=confusions is not None), fontsize=15
        )
        _label_axes(ax, config.target_state)
        ax.set_prop_cycle(color=[to_hex("C1")])  # The color of the points in Analyze.
        viewer = live_errorbar(ax, capsize=2, marker="s")
        fig.show()

        @context.plots.on_plot_thread
        def update_view(sums: NDArray[np.float64]) -> tuple[Artist, ...]:
            return viewer.set(
                scales, *_return_probability(sums, confusions, config.target_state)
            )

        # 3. Acquire the whole scan in every round.
        buffer = SignalBuffer(
            (len(scales), 3, 3), dtype=np.float64, on_update=update_view
        )
        prog = _build_program(config, scales, readout_cfg, reset_cfg, context.soccfg)
        # select_pair_tones put Qubit1 at position 0 and Qubit2 at 1.
        classes = [Classify("terminal", 0), Classify("terminal", 1)]
        with Schedule(buffer, scope=context.scope) as sched:
            run_acquire_reduced(
                sched,
                prog,
                context.soc,
                reducer=shot_sums(prog, classes),
                rounds=config.rounds,
                options=RunOptions(),
            )
        return CZAmplitudeResult(scales, buffer.array)

    def analyze(
        self,
        source: RunRecord[CZAmplitudeCfg, CZAmplitudeResult],
        options: CZAmplitudeOptions,
        *,
        plots: Plots,
    ) -> CZAmplitudeAnalysis:
        """Fit a cosine that starts at multiplier 0 and find where it completes one turn.

        Points up to the first one without counts are fitted. If no full turn can be
        reported, the figure keeps the points and gives the reason. A missing cfg or
        mismatched count axes raise ValueError. Nothing is written back.
        """
        cfg, result = source.cfg, source.result
        if cfg is None:
            raise ValueError("CZ amplitude analysis requires the saved cfg")
        if result.sums.shape != (cfg.scale.expts, 3, 3):
            raise ValueError("CZ amplitude counts must be multiplier × 3 × 3")

        # 1. Undo readout errors if both matrices exist.
        confusions = (
            qubit_confusions(cfg.readout, cfg.qubit1_tone, cfg.qubit2_tone)
            if options.readout_correction
            else None
        )
        returned, sem = _return_probability(result.sums, confusions, cfg.target_state)

        # 2. Fit the measured points from multiplier 0 up to the first gap.
        errors = outcome_fit_errors(
            result.sums, confusions, return_outcome(cfg.target_state)
        )
        gaps = np.flatnonzero(~np.isfinite(errors))
        count = int(gaps[0]) if len(gaps) else len(errors)
        scales = result.scales[:count]
        rate = _fit_oscillation(
            scales, returned[:count], errors[:count], decay=options.decay
        )
        answer = _full_turn(rate, result.scales[count - 1])

        # 3. Draw the Live curve with the fit and the full turn.
        fig, ax = plots.subplots(
            num="cz_amplitude", figsize=(12, 9), layout="constrained"
        )
        title = _title(cfg.target_state, corrected=confusions is not None)
        fig.suptitle(f"{title}\n{_headline(answer)}", fontsize=15)
        _label_axes(ax, cfg.target_state)
        ax.errorbar(
            result.scales,
            returned,
            yerr=sem,
            fmt="s-" if rate.parameters is None else "s",
            color="C1",
            markersize=5,
            linewidth=1,
            capsize=2,
            label="Measured ± shot SEM",
        )
        if rate.parameters is not None:
            dense = np.linspace(scales[0], scales[-1], 401)
            decay = np.inf if rate.decay_time is None else rate.decay_time
            ax.plot(dense, cosine(dense, *rate.parameters, decay), "k-", label="Fit")
        if answer.scale is not None:
            ax.axvline(answer.scale, color="C3", ls="--", label="One full turn")
        fig.legend(loc="outside lower center", ncols=3)
        return answer


def _title(target: TargetState, *, corrected: bool) -> str:
    """Name the experiment as Run and Analyze both show it."""
    note = " · Readout corrected" if corrected else ""
    return f"CZ amplitude · Target {target}{note}"


def _label_axes(ax: Axes, target: TargetState) -> None:
    qubit1, qubit2 = ("ge"[state] for state in return_outcome(target))
    ax.set(
        xlabel="Common CZ gain multiplier",
        ylabel=f"P({qubit1},{qubit2}) after double Xπ",
    )


def _return_probability(
    sums: NDArray[np.float64], confusions: Confusions | None, target: TargetState
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the probability of an unchanged target and its shot standard error.

    Both are (Ns,) and NaN where nothing was measured. confusions=None keeps the
    measured fractions.
    """
    outcome = return_outcome(target)
    selected = np.zeros((1, 3, 3))
    selected[0][outcome] = 1
    returned = joint_populations(sums, confusions).probabilities[..., *outcome]
    variance = joint_covariance(sums, confusions, selected)[..., 0, 0]
    return returned, np.sqrt(variance)


def _fit_oscillation(
    scales: NDArray[np.float64],
    returned: NDArray[np.float64],
    errors: NDArray[np.float64],
    *,
    decay: bool,
) -> RabiRate:
    """Fit a cosine that starts at multiplier 0; its rate counts turns per multiplier.

    Every point must be measured. Without a usable fit, parameters is None and
    reason says why.
    """
    reason = None
    if len(scales) < 5:
        reason = f"Only {len(scales)} multipliers before the first gap have counts; the fit needs five"
    elif scales[0] != 0:
        reason = "The scan must start at multiplier 0"
    if reason is not None:
        return RabiRate(None, None, reason, None, None, None)
    # The multiplier takes the place of the duration: at a fixed length, the drive turns
    # the state by an angle proportional to it. At 0 nothing turns, so the phase is fixed.
    (rate,) = fit_duration_rates(
        scales,
        ReturnData(
            values=returned[None],
            complete=np.ones((1, len(scales)), dtype=np.bool_),
            errors=errors[None],
        ),
        fit_phase=False,
        decay=decay,
    )
    return rate


def _full_turn(rate: RabiRate, last_scale: float) -> CZAmplitudeAnalysis:
    """Report the multiplier of one full turn, or why the fit does not give one.

    last_scale ends the fitted points. The turn is full where the phase reaches 360°.
    With decay, the return peaks slightly before that.
    """
    if rate.parameters is None or rate.covariance is None:
        return CZAmplitudeAnalysis(reason=rate.reason, fit_quality=rate.quality)
    offset, contrast, turns, _ = rate.parameters
    period = 1 / turns
    reason = None
    if period > last_scale:
        reason = f"One full turn would take a multiplier of {period:.4g}; the fitted points end at {last_scale:.4g}"
    elif contrast < 0:
        reason = "The fitted return is lowest without a drive, not complete"
    return CZAmplitudeAnalysis(
        scale=period if reason is None else None,
        period=period,
        error=float(np.sqrt(rate.covariance[2, 2])) * period**2,
        offset=offset,
        contrast=contrast,
        fit_quality=rate.quality,
        reason=reason,
    )


def _headline(answer: CZAmplitudeAnalysis) -> str:
    """Give the multiplier with its fit standard error, or why it is missing."""
    if answer.scale is None or answer.error is None:
        return fill(f"No full turn: {answer.reason}", width=105)
    line = f"Gain multiplier = {with_error(answer.scale, answer.error)}"
    if answer.fit_quality is not None and answer.fit_quality.r2 is not None:
        line += f" · R² = {answer.fit_quality.r2:.3f}"
    return line
