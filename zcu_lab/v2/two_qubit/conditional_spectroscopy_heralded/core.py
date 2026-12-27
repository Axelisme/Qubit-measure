"""Conditional spectroscopy grouped by a herald and the X mask played after it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, ClassVar, Self

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from numpy.typing import NDArray
from pydantic import Field, model_validator
from zcu_tools.analysis.fitting.spectrum import SpectrumFit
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
    shot_sums,
)
from zcu_tools.program.v2.modules import MuxReadout

from zcu_lab.v2.support import live_errorbar
from zcu_lab.v2.support.paired_counts import (
    Confusions,
    heralded_covariance,
    heralded_populations,
    qubit_confusions,
    validate_qubit_tones,
)

from .._conditional_spectra import (
    SpectroscopyAnalysis,
    SpectroscopyOptions,
    fit_dips,
    summarize_dips,
)
from .._readout import select_pair_tones


@dataclass(frozen=True)
class HeraldedSpectroscopyResult:
    """Unnormalized float64 counts (F, 4, 3, 3, 3, 3) and their F probe RFs in MHz.

    The second sums axis is the X mask played after the herald: II, IX, XI, XX
    on Qubit1, Qubit2. Then come herald Qubit1 and Qubit2, and terminal Qubit1
    and Qubit2, each g/e/Other. Completed rounds accumulate without averaging
    and survive cancellation; unmeasured points stay NaN.
    """

    frequencies: NDArray[np.float64]
    sums: NDArray[np.float64]


class HeraldedSpectroscopyCfg(ConfigBase):
    """Optional reset, herald, X mask, two-line probe, double Xπ, readout.

    The herald and the terminal readout are the same module, whose post_delay is
    the wait before the mask. The scan replaces the RF of both gate pulses with
    one common value in MHz and keeps their other settings. The tone indices
    address the full readout, of which only those two tones are played.
    Qubit1/Qubit2 require circle classifiers with radii from GE Post. Reset
    takes ordinary modules, not a herald filter.
    """

    reset: Annotated[
        Reset.Cfg | None,
        FieldMeta(
            label="Reset",
            description="Select an ordinary reset before the herald; leave blank to omit it.",
        ),
    ] = None
    x180_qubit1: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit1 Xπ",
            description="Rabi-calibrated Qubit1 flip for the X mask and before readout.",
        ),
    ]
    x180_qubit2: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit2 Xπ",
            description="Rabi-calibrated Qubit2 flip for the X mask and before readout.",
        ),
    ]
    gate: Annotated[
        CZGate.Cfg,
        FieldMeta(
            label="Gate",
            description="Play both CZ pulses as the probe at the scanned common RF.",
        ),
    ]
    readout: Annotated[
        MuxReadout.Cfg,
        FieldMeta(
            label="Mux readout",
            description="Enter the full mux module used for the herald and the terminal readout, with GE Post circle radii for both qubits.",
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
    frequency: Annotated[
        SweepCfg,
        FieldMeta(
            label="Common probe RF frequency",
            unit="MHz",
            description="Enter the RF sweep that both probe pulses follow.",
        ),
    ]
    reps: Annotated[
        int,
        FieldMeta(
            label="Reps",
            unit="count",
            description="Enter attempted shots per frequency and X mask in one round.",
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
            description="Enter the wait after each shot before the next herald.",
        ),
    ]

    @model_validator(mode="after")
    def validate_pair(self) -> Self:
        """Require both calibrated tones and each probe on its qubit's Xπ generator."""
        validate_qubit_tones(self.readout, self.qubit1_tone, self.qubit2_tone)
        if (
            self.gate.pulse_qubit1.ch != self.x180_qubit1.ch
            or self.gate.pulse_qubit2.ch != self.x180_qubit2.ch
        ):
            raise ValueError("Each probe must use its qubit's calibrated Xπ generator")
        return self


def restore_result(
    data: GroupedLoadData[HeraldedSpectroscopyCfg],
) -> HeraldedSpectroscopyResult:
    """Restore summed counts and their frequency axis from a native file.

    Files without the sums variable raise ValueError. The loaded data is not
    changed and no raw IQ is reconstructed.
    """
    sums = data.variable("sums")
    return HeraldedSpectroscopyResult(
        frequencies=sums.axes[5].astype(np.float64), sums=sums.z.astype(np.float64)
    )


_STATES = ("gg", "ge", "eg", "ee")  # Herald XOR X mask, on Qubit1, Qubit2.
_RETURNS = ("ee", "eg", "ge", "gg")  # What the double Xπ makes of each state.
_MARKERS = ("o", "s", "^", "D")
_MARKER_SIZE = 4
_CAP_SIZE = 1.6


def _return_spectra(
    sums: NDArray[np.float64], confusions: Confusions | None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return each state's joint return probability after double Xπ and its shot SEM.

    sums is laid out as in HeraldedSpectroscopyResult. Merge the four masks into
    the state before the probe, herald XOR mask, dropping herald Other. Both
    outputs are (4, F) in _STATES order, corrected for readout errors unless
    confusions is None.
    """
    states = np.arange(4)
    # The double Xπ exchanges g (0) and e (1) on both qubits.
    terminal_qubit1, terminal_qubit2 = np.divmod(3 - states, 2)
    fractions = heralded_populations(sums, confusions).probabilities
    weights = np.zeros((4, 4, 3, 3))
    weights[states, states, terminal_qubit1, terminal_qubit2] = 1
    covariance = heralded_covariance(sums, confusions, weights)
    variances = covariance[:, states, states]
    return (
        fractions[:, states, terminal_qubit1, terminal_qubit2].T,
        np.sqrt(variances).T,
    )


def _by_mask(counts: NDArray[np.float64]) -> NDArray[np.float64]:
    """View acquired (F, 2, 2, 3, 3, 3, 3) counts with one II/IX/XI/XX mask axis."""
    return counts.reshape(len(counts), 4, 3, 3, 3, 3)


def _label_axes(ax: Axes, *, corrected: bool) -> None:
    """Label the spectrum axes shared by Run and Analyze."""
    ax.set_xlabel("Common probe RF frequency (MHz)")
    ax.set_ylabel("Joint probability after double Xπ")
    ax.ticklabel_format(axis="x", useOffset=False, style="plain")
    note = f"{'Readout corrected · ' if corrected else ''}±1 shot SEM"
    ax.set_title(note, loc="right", fontsize=12)


class HeraldedSpectroscopyExp(
    Experiment[HeraldedSpectroscopyResult, HeraldedSpectroscopyCfg]
):
    """Compare the four transitions, naming each state by herald XOR X mask."""

    # ADR-0093: classify during acquisition and persist the joint class counts.
    AXES_SPEC: ClassVar[
        GroupedAxesSpec[HeraldedSpectroscopyResult, HeraldedSpectroscopyCfg]
    ] = GroupedAxesSpec(
        variables=(
            VariableSpec(
                variable="sums",
                axes=(
                    VariableAxisSpec.generated_arange(label="terminal_qubit2", unit=""),
                    VariableAxisSpec.generated_arange(label="terminal_qubit1", unit=""),
                    VariableAxisSpec.generated_arange(label="herald_qubit2", unit=""),
                    VariableAxisSpec.generated_arange(label="herald_qubit1", unit=""),
                    VariableAxisSpec(
                        label="X mask (0=II, 1=IX, 2=XI, 3=XX)",
                        unit="",
                        values=(0, 1, 2, 3),
                        dtype=np.int64,
                    ),
                    VariableAxisSpec(
                        label="Probe frequency",
                        unit="Hz",
                        field_name="frequencies",
                        scale=1e6,
                    ),
                ),
                z=VariableZSpec(
                    field_name="sums",
                    label="Herald × terminal class counts",
                    unit="",
                    dtype=np.float64,
                ),
            ),
        ),
        result_type=HeraldedSpectroscopyResult,
        cfg_type=HeraldedSpectroscopyCfg,
        # ADR-0063: Removing persisted DC and contrast fields needs a new cfg major.
        cfg_schema_version="6.0",
        tag="two_qubit/conditional_spectroscopy_heralded",
        result_builder=restore_result,
    )

    def run(
        self, config: HeraldedSpectroscopyCfg, *, context: RunContext
    ) -> HeraldedSpectroscopyResult:
        """Acquire reset if set → herald → X mask → probe → double Xπ → terminal readout.

        Each repetition scans the RF in hardware and takes the masks II, IX, XI
        and XX at every RF. Return unnormalized counts of the completed rounds.
        """
        # 1. Plan the RF axis and keep only the two qubits' tones.
        frequencies = sweep2array(config.frequency)
        readout_cfg, _ = select_pair_tones(
            config.readout, None, config.qubit1_tone, config.qubit2_tone
        )
        confusions = qubit_confusions(
            config.readout, config.qubit1_tone, config.qubit2_tone
        )

        # 2. Show the four return probabilities on one axis.
        fig, ax = context.plots.subplots(
            num="spectra", figsize=(12, 9), layout="constrained"
        )
        fig.suptitle("Heralded conditional spectroscopy", fontsize=15)
        _label_axes(ax, corrected=confusions is not None)
        traces = [
            live_errorbar(
                ax, label=f"{state} → P({back})", capsize=_CAP_SIZE, marker=marker
            )
            for state, back, marker in zip(_STATES, _RETURNS, _MARKERS, strict=True)
        ]
        for line in ax.get_lines():
            line.set_markersize(_MARKER_SIZE)
        ax.legend(loc="lower left", title="Preparation → readout", title_fontsize=10)
        fig.show()

        @context.plots.on_plot_thread
        def update_view(sums: NDArray[np.float64]) -> tuple[Artist, ...]:
            values, errors = _return_spectra(_by_mask(sums), confusions)
            for trace, value, error in zip(traces, values, errors, strict=True):
                trace.set(frequencies, value, error)
            return (fig,)

        # 3. Reps → RF → Qubit1 mask → Qubit2 mask, all in hardware.
        buffer = SignalBuffer(
            (len(frequencies), 2, 2, 3, 3, 3, 3),
            dtype=np.float64,
            on_update=update_view,
        )
        with Schedule(buffer, scope=context.scope) as sched:
            builder = TimelineBuilder(
                context.soccfg, reps=config.reps, relax_delay=config.relax_delay
            )
            frequency = builder.add_sweep("frequency", config.frequency)
            builder.add_loop("mask_qubit1", 2)  # 0 = I, 1 = Xπ
            builder.add_loop("mask_qubit2", 2)  # 0 = I, 1 = Xπ (inner)
            x180_qubit1 = Pulse("x180_qubit1", config.x180_qubit1)
            x180_qubit2 = Pulse("x180_qubit2", config.x180_qubit2)
            readout = MuxReadout("readout", readout_cfg)
            if config.reset is not None:
                builder.emit(Reset("reset", config.reset, terminal=readout))
            builder.emit(readout, tag="herald")

            # Flip each qubit that its mask selects; I waits as long as Xπ.
            builder.fork("default", into=["mask_qubit1", "mask_qubit2"])
            with (
                builder.branch(
                    by="mask_qubit1", align_timeline=True, timeline="mask_qubit1"
                ) as cases,
                cases.case(1),
            ):
                builder.emit(x180_qubit1)
            with (
                builder.branch(
                    by="mask_qubit2", align_timeline=True, timeline="mask_qubit2"
                ) as cases,
                cases.case(1),
            ):
                builder.emit(x180_qubit2)
            builder.join("mask_qubit1", "mask_qubit2", into="default")

            # Drive both lines at the scanned RF.
            builder.fork("default", into=["probe_qubit1", "probe_qubit2"])
            for name, pulse in (
                ("probe_qubit1", config.gate.pulse_qubit1),
                ("probe_qubit2", config.gate.pulse_qubit2),
            ):
                builder.emit(Pulse(name, pulse, freq=frequency), timeline=name)
            builder.join("probe_qubit1", "probe_qubit2", into="default")

            # Start both contrast flips together and read after the longer one.
            builder.fork("default", into=["contrast_qubit1", "contrast_qubit2"])
            builder.emit(x180_qubit1, timeline="contrast_qubit1")
            builder.emit(x180_qubit2, timeline="contrast_qubit2")
            builder.join("contrast_qubit1", "contrast_qubit2", into="default")
            builder.emit(readout, tag="terminal")
            prog = builder.build()
            # select_pair_tones put Qubit1 at position 0 and Qubit2 at 1.
            axes = [
                Classify(read, position)
                for read in ("herald", "terminal")
                for position in (0, 1)
            ]
            run_acquire_reduced(
                sched,
                prog,
                context.soc,
                reducer=shot_sums(prog, axes),
                rounds=config.rounds,
                options=RunOptions(),
            )
        return HeraldedSpectroscopyResult(
            frequencies=frequencies, sums=_by_mask(buffer.array)
        )

    def analyze(
        self,
        source: RunRecord[HeraldedSpectroscopyCfg, HeraldedSpectroscopyResult],
        options: SpectroscopyOptions,
        *,
        plots: Plots,
    ) -> SpectroscopyAnalysis:
        """Fit one dip per prepared state, tabulate their differences and return them.

        Terminal Other stays in the denominator; herald Other is dropped. A
        state without a fit keeps its points and the table gives the reason;
        the other states are unaffected. A missing cfg or mismatched count axes
        raise ValueError. Nothing is written back.
        """
        cfg, result = source.cfg, source.result
        if cfg is None:
            raise ValueError(
                "Heralded conditional spectroscopy analysis requires the saved cfg"
            )
        if result.sums.shape != (cfg.frequency.expts, 4, 3, 3, 3, 3):
            raise ValueError(
                "Heralded conditional spectroscopy counts must be "
                "frequency × 4 × 3 × 3 × 3 × 3"
            )
        # 1. Undo readout errors if both matrices exist, then fit each state alone.
        confusions = (
            qubit_confusions(cfg.readout, cfg.qubit1_tone, cfg.qubit2_tone)
            if options.readout_correction
            else None
        )
        values, errors = _return_spectra(result.sums, confusions)
        fits = fit_dips(result.frequencies, values, options)

        # 2. Draw the Live overlay with the fits, above both tables.
        fig, _ = plots.subplots(
            2,
            1,
            num="spectra",
            figsize=(12, 9),
            layout="constrained",
            gridspec_kw={"height_ratios": (2.5, 1)},
        )
        ax, table = fig.axes
        fig.suptitle("Heralded conditional spectroscopy", fontsize=15)
        _label_axes(ax, corrected=confusions is not None)
        for state, fit in enumerate(fits):
            fitted = not isinstance(fit, str)
            ax.errorbar(
                result.frequencies,
                values[state],
                yerr=errors[state],
                color=f"C{state}",
                marker=_MARKERS[state],
                markersize=_MARKER_SIZE,
                linestyle="none" if fitted else "-",
                linewidth=0.9,
                capsize=_CAP_SIZE,
                alpha=0.65,
            )
            if fitted:
                _draw_fit(ax, fit, f"C{state}")
        _draw_legend(ax, fits)
        _draw_tables(table, fits)
        return summarize_dips(fits)


def _draw_fit(ax: Axes, fit: SpectrumFit, color: str) -> None:
    """Draw one fitted dip over its window, its center and the other candidates."""
    grid = np.linspace(fit.freqs.min(), fit.freqs.max(), 500)
    ax.plot(grid, 1 - fit.evaluate(grid), color=color, linewidth=1.8)
    ax.axvline(fit.freq, color=color, linestyle=":", linewidth=1.1, alpha=0.78)
    others = [peak for peak in fit.peaks if peak != fit.selected_peak]
    ax.plot(
        [peak.center for peak in others],
        [1 - peak.height for peak in others],
        "v",
        color=color,
        markerfacecolor="none",
        markersize=9,
    )


def _draw_legend(ax: Axes, fits: tuple[SpectrumFit | str, ...]) -> None:
    """Explain the line styles; the table below names each state's marker."""
    handles = [
        Line2D([], [], marker="o", ls="", ms=4, color="0.35", label="Data ± shot SEM")
    ]
    drawn = [fit for fit in fits if not isinstance(fit, str)]
    if drawn:
        handles += [
            Line2D([], [], linewidth=1.8, color="0.2", label="Lorentzian fit"),
            Line2D([], [], linestyle=":", color="0.35", label="Fitted center"),
        ]
    if any(len(fit.peaks) > 1 for fit in drawn):
        handles.append(
            Line2D(
                [], [], marker="v", ls="", mfc="none", color="0.35", label="Other dips"
            )
        )
    ax.legend(handles=handles, loc="lower left")


def _draw_tables(ax: Axes, fits: tuple[SpectrumFit | str, ...]) -> None:
    """List each state's fit on the left and its signed detunings on the right.

    A detuning is the column's fitted center minus the row's. A state without a
    fit shows its reason, and its detunings read "no dip fit".
    """
    ax.set(xlim=(0, 1), ylim=(0, 6))
    ax.set_axis_off()
    ax.axvspan(0.586, 0.588, color="#cdd9e1", linewidth=0)
    ax.axhspan(4, 5, color="#e7eef4", linewidth=0, zorder=0)
    ax.text(0.011, 5.48, "Selected dips (MHz)", fontweight="bold", va="center")
    ax.text(
        0.603,
        5.48,
        "Detuning (MHz)  ·  column − target",
        fontweight="bold",
        va="center",
    )
    columns = (0.075, 0.216, 0.365, 0.507, 0.635, 0.709, 0.790, 0.871, 0.952)
    headers = ("Prep → readout", "Fit window", "Center ± SE", "FWHM ± SE", "Target")
    for x, header in zip(columns, (*headers, *_STATES), strict=True):
        ax.text(
            x, 4.5, header, fontsize=10, fontweight="bold", ha="center", va="center"
        )
    for row, fit in enumerate(fits):
        y = 3.5 - row
        if row % 2:
            ax.axhspan(y - 0.5, y + 0.5, color="#f3f7fa", linewidth=0, zorder=0)
        ax.plot(0.019, y, marker=_MARKERS[row], color=f"C{row}", markersize=6)
        name = f"{_STATES[row]} → P({_RETURNS[row]})"
        if isinstance(fit, str):
            cells = [name, "", fit, ""]
        else:
            cells = [
                name,
                f"{fit.freqs.min():.2f}–{fit.freqs.max():.2f}",
                f"{fit.freq:.3f} ± {fit.freq_err:.3f}",
                f"{fit.fwhm:.3f} ± {fit.fwhm_err:.3f}",
            ]
        cells.append(_STATES[row])
        for column, other in enumerate(fits):
            if column == row:
                cells.append("—")
            elif isinstance(fit, str) or isinstance(other, str):
                cells.append("no dip fit")
            else:
                cells.append(f"{other.freq - fit.freq:+.3f}".replace("-", "−"))
        for x, cell in zip(columns, cells, strict=True):
            target = x == columns[4]
            ax.text(
                x,
                y,
                cell,
                fontsize=10.5,
                fontweight="bold" if target else "normal",
                color=f"C{row}" if target else "#152a3d",
                ha="center",
                va="center",
            )
