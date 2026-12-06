"""Measure T1 readout-chain statistics without a qubit drive pulse."""

from dataclasses import dataclass
from math import isfinite
from typing import Annotated, ClassVar

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from numpy.typing import NDArray
from pydantic import BaseModel, Field
from zcu_tools.analysis.failure import AnalysisFailed
from zcu_tools.analysis.readout_chain_cold import (
    ColdReadoutChainFit,
    ReadoutChainFParameters,
    ReadoutChainStatus,
    fit_readout_chain_cold,
)
from zcu_tools.analysis.readout_chain_correlation import (
    readout_chain_correlation,
    readout_chain_correlation_sem,
)
from zcu_tools.analysis.readout_chain_fit import ReadoutChainSweep
from zcu_tools.analysis.readout_chain_model import (
    ReadoutChainParams,
    expected_n90,
    f_mode_share,
    relaxed_start_correlation,
    wait_mode_amplitudes,
)
from zcu_tools.analysis.readout_chain_stats import n90_sums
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

from zcu_lab.v2.support import live_errorbar

_SEGMENTS = 8
_N90 = 90
# Each buffer row contains N90 sums followed by the cycle count.
_ACQUISITION_COLUMNS = _N90 + 1


class ReadoutChainT1Cfg(ConfigBase):
    """Single-tone readout, linear wait sweep in µs, and acquisition counts.

    readout configures all sixteen reads in a cycle. delay is the wait before
    each pair. reps counts cycles per point per round; rounds counts repeated
    acquisitions. Both counts must be positive. There is no inter-cycle wait.
    """

    readout: Annotated[PulseReadout.Cfg, FieldMeta(label="Readout")]
    delay: Annotated[
        SweepCfg,
        FieldMeta(label="Wait before each read pair", unit="µs"),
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
    ] = 6


@dataclass(frozen=True)
class ReadoutChainT1Result:
    """Quantized delays (µs), N90 sums, and completed cycles at each point.

    delays is float64 (points,). n90_sums is float64 (points, 90) in N90
    order and uses the acquisition IQ unit without further normalization.
    cycle_counts is int64 (points,). An unmeasured point has count zero and
    NaN sums. To obtain moment means, divide each measured row by its count.
    """

    delays: NDArray[np.float64]
    n90_sums: NDArray[np.float64]
    cycle_counts: NDArray[np.int64]


class ReadoutChainT1Analysis(BaseModel):
    """Scalar Primary results in µs, 1/µs and population fractions, never temperature."""

    t1_us: float | None = Field(
        description="Decay time in µs of the wait mode with the larger share of the population correlation: the g/e relaxation time 1/(Γ↑ + Γ↓), or the f decay time 1/(Γ_fg + Γ_fe) when t1_is_f_decay; null if not estimable."
    )
    t1_err_us: float | None = Field(
        description="T1 standard error in µs; null when t1_is_f_decay or not estimable."
    )
    t1_is_f_decay: bool = Field(
        description="True when the f wait mode carries the larger share of the population correlation, so t1_us is the f decay time and t1b_us the g/e relaxation time."
    )
    thermal_e_population: float | None = Field(
        description="Thermal e fraction (unitless); null at zero up rate or if not estimable."
    )
    thermal_e_population_err: float | None = Field(
        description="Thermal e standard error (unitless); null at zero up rate or if not estimable."
    )
    thermal_e_upper95: float | None = Field(
        description="One-sided 95% thermal e fraction limit; null unless estimable at zero up rate."
    )
    gamma_up: float = Field(description="Thermal up-transition rate in 1/µs.")
    gamma_up_err: float | None = Field(
        description="Up-rate standard error in 1/µs; null if not estimable."
    )
    gamma_down: float = Field(description="Thermal down-transition rate in 1/µs.")
    gamma_down_err: float | None = Field(
        description="Down-rate standard error in 1/µs; null if not estimable."
    )
    status: ReadoutChainStatus = Field(
        description="Three-state completion, f not significant, or three-state fit incomplete."
    )
    residual_j: float = Field(
        description="Sum of squared weighted N90 residuals (unitless)."
    )
    dof: int = Field(
        description="Residual degrees of freedom: N90 values minus fitted parameters."
    )
    residual_line: float = Field(description="Residual warning line: dof + 3√(2·dof).")
    residual_warning: bool = Field(
        description="True if residual J exceeds the warning line."
    )
    f_parameters: ReadoutChainFParameters | None = Field(
        description="Parameters involving f in a completed three-state fit; null for either two-state result."
    )
    t1b_us: float | None = Field(
        description="Decay time in µs of the other wait mode, the one with the smaller share; null for either two-state result or when the f and g/e decays cannot be separated."
    )
    t1b_share: float | None = Field(
        description="Fraction 0–0.5 of the same-state population correlation, after a thermal qubit is read twice, carried by the T1b mode; null when t1b_us is null."
    )
    elapsed_s: float = Field(
        description="Fit wall time in seconds, excluding plot projection."
    )

    @property
    def status_text(self) -> str:
        """Return the operator-facing model selection and independent residual warning."""
        text = {
            ReadoutChainStatus.COMPLETED: "Complete (three-state fit)",
            ReadoutChainStatus.F_NOT_SIGNIFICANT: "f not significant (two-state fit)",
            ReadoutChainStatus.THREE_STATE_INCOMPLETE: "Three-state fit incomplete (two-state fit)",
        }[self.status]
        if self.residual_warning:
            return f"{text}; residual above warning line (possible wrong solution)"
        return text


def _restore_result(data: GroupedLoadData[ReadoutChainT1Cfg]) -> ReadoutChainT1Result:
    sums = data.variable("n90_sums")
    cycles = data.variable("cycle_counts")
    delays = sums.axes[1]
    if not np.array_equal(delays, cycles.axes[0]):
        raise ValueError("N90 sums and cycle counts must share the same delay axis")
    return ReadoutChainT1Result(delays, sums.z, cycles.z)


_DELAY_AXIS = VariableAxisSpec(label="Delay", unit="s", field_name="delays", scale=1e-6)


class ReadoutChainT1Exp(Experiment[ReadoutChainT1Result, ReadoutChainT1Cfg]):
    """Acquire N90 from eight wait/read/read segments per cycle.

    AXES_SPEC maps delays, N90 sums and cycle counts to Native readout_chain_t1
    data. Individual IQ shots are neither returned nor persisted.
    """

    AXES_SPEC: ClassVar[GroupedAxesSpec[ReadoutChainT1Result, ReadoutChainT1Cfg]] = (
        GroupedAxesSpec(
            variables=(
                VariableSpec(
                    variable="n90_sums",
                    axes=(
                        VariableAxisSpec(
                            label="N90 statistic", unit="", values=tuple(range(_N90))
                        ),
                        _DELAY_AXIS,
                    ),
                    z=VariableZSpec("n90_sums", label="N90 sums", unit=""),
                ),
                VariableSpec(
                    variable="cycle_counts",
                    axes=(_DELAY_AXIS,),
                    z=VariableZSpec(
                        "cycle_counts", label="Cycles", unit="count", dtype=np.int64
                    ),
                ),
            ),
            result_type=ReadoutChainT1Result,
            cfg_type=ReadoutChainT1Cfg,
            cfg_schema_version="3.0",
            tag="readout_chain_t1",
            result_builder=_restore_result,
            labber_layout="independent",
        )
    )

    def run(
        self, cfg: ReadoutChainT1Cfg, /, *, context: RunContext
    ) -> ReadoutChainT1Result:
        """Sweep the wait in a cycle of eight read pairs, without driving the qubit.

        Use context for acquisition and plot projected IQ correlation across
        each wait without error bars. Accumulate sums and counts over completed
        rounds only. Timing, acquisition and invalid sweep errors propagate;
        cancellation keeps completed rounds.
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
        ax.set_title("Readout-chain T1", pad=28)
        ax.set(xlabel="Wait τ (µs)", ylabel="Read-pair correlation r(τ)")
        (measured,) = ax.plot([], [], "o", color="C0", label="Measured")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1), borderaxespad=0)

        @context.plots.on_plot_thread
        def update(data: NDArray[np.float64]) -> tuple[Artist, ...]:
            correlation = readout_chain_correlation(data[:, :_N90], _cycle_counts(data))
            measured.set_data(delays, correlation.values)
            ax.relim()
            ax.autoscale_view()
            return (measured,)

        fig.show()

        def round_sums(shots: ShotIQ, mask: NDArray[np.bool_]) -> NDArray[np.float64]:
            if not mask.all():
                raise ValueError("Readout-chain acquisition requires unmasked cycles")
            reads = shots[cfg.readout.ro_ch]
            points, cycles = reads.shape[:2]
            sums = n90_sums(reads.reshape(points, cycles, _SEGMENTS, 2, 2))
            counts = np.full(points, cycles, dtype=np.float64)
            return np.column_stack((sums, counts))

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
        data = buffer.array
        return ReadoutChainT1Result(delays, data[:, :_N90].copy(), _cycle_counts(data))

    def analyze(
        self,
        source: RunRecord[ReadoutChainT1Cfg, ReadoutChainT1Result],
        options: None,
        *,
        plots: Plots,
    ) -> ReadoutChainT1Analysis:
        """Fit the acquired N90 sweep and show correlation and model on one IQ axis.

        Only completed cycles count. Pass None for options; the saved cfg is
        not needed. The plot converts each measured correlation to a wait
        that starts from a relaxed qubit, so the model curve is two pure
        exponentials; without a g/e decay it shows the measured r(τ). The
        error bars are sampling errors under the fitted model.
        If their covariance calculation fails numerically, show the measured
        points without bars and still return the fit. Raise AnalysisFailed if
        there are fewer than two measured waits or no usable two-state fit.
        Invalid N90 data and errors outside that calculation propagate.
        """
        del options
        result = source.result
        measured = readout_chain_correlation(result.n90_sums, result.cycle_counts)
        acquired = result.cycle_counts > 0
        waits = result.delays[acquired]
        if np.unique(waits).size < 2:
            raise AnalysisFailed(
                "Readout-chain T1 needs at least two distinct measured waits."
            )

        counts = result.cycle_counts[acquired]
        sums = result.n90_sums[acquired]
        fit = fit_readout_chain_cold(
            ReadoutChainSweep(waits, sums / counts[:, None], counts)
        )
        if fit is None:
            raise AnalysisFailed(
                "Readout-chain T1 did not obtain a usable two-state fit."
            )
        summary = _analysis_summary(fit)

        try:
            sem = readout_chain_correlation_sem(
                waits, counts, fit.parameters, axis=measured.axis
            )
        except (np.linalg.LinAlgError, FloatingPointError):
            # The same covariance failure can leave a usable A without fit errors.
            sem = None
        dense = np.linspace(waits.min(), waits.max(), 241)
        # On the measured axis, mean N90 is equivalent to a sum over one cycle.
        model_at_waits = readout_chain_correlation(
            expected_n90(waits, fit.parameters),
            np.ones(waits.size, dtype=np.int64),
            axis=measured.axis,
        ).values
        rates = fit.parameters.wait_rates
        if rates.ge + rates.eg > 0.0:
            # Each wait starts from the state the previous reads left, so r(τ)
            # is not two exponentials. Rescale each point to a relaxed start,
            # the reference that also splits T1 from T1b.
            to_relaxed = (
                relaxed_start_correlation(waits, fit.parameters, measured.axis)
                / model_at_waits
            )
            curve = relaxed_start_correlation(dense, fit.parameters, measured.axis)
            ylabel = "Read-pair correlation from a relaxed start"
        else:
            # Without a g/e decay there is no thermal state to start from.
            to_relaxed = np.ones(waits.size)
            curve = readout_chain_correlation(
                expected_n90(dense, fit.parameters),
                np.ones(dense.size, dtype=np.int64),
                axis=measured.axis,
            ).values
            ylabel = "Read-pair correlation r(τ)"
        values = measured.values[acquired] * to_relaxed

        fig, ax = plots.subplots(num="fit", figsize=(12, 9))
        ax.set_title("Readout-chain T1 · Analyze", pad=28)
        ax.set(xlabel="Wait τ (µs)", ylabel=ylabel)
        if sem is None:
            ax.plot(waits, values, "o", color="C0", label="Measured")
        else:
            viewer = live_errorbar(ax, connect=False, capsize=3, label="Measured")
            viewer.set(waits, values, sem * np.abs(to_relaxed))
        ax.plot(dense, curve, "-", color="C1", label="N90 model fit")
        _plot_longer_decay(ax, dense, fit.parameters, measured.axis, summary)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, borderaxespad=0)
        _annotate_fit(ax, summary)
        fig.show()
        return summary


def _plot_longer_decay(
    ax: Axes,
    dense: NDArray[np.float64],
    parameters: ReadoutChainParams,
    axis: NDArray[np.float64],
    summary: ReadoutChainT1Analysis,
) -> None:
    """Dash the longer of T1 and T1b alone, when the result box shows T1b."""
    shown = _shown_t1b(summary)
    if shown is None or summary.t1_us is None:
        return
    # As in an ordinary two-exponential T1, dash the longer decay alone.
    amplitudes = wait_mode_amplitudes(parameters, axis)
    t1_amplitude, t1b_amplitude = (
        (amplitudes.f, amplitudes.ge)
        if summary.t1_is_f_decay
        else (amplitudes.ge, amplitudes.f)
    )
    if summary.t1_us >= shown[0]:
        name, time, amplitude = "T1", summary.t1_us, t1_amplitude
    else:
        name, time, amplitude = "T1b", shown[0], t1b_amplitude
    ax.plot(
        dense,
        amplitude * np.exp(-dense / time),
        "--",
        color="C1",
        label=f"{name} decay alone",
    )


def _analysis_summary(fit: ColdReadoutChainFit) -> ReadoutChainT1Analysis:
    estimates, errors = fit.estimates, fit.standard_errors
    ge_time = _finite_or_none(estimates.t1_us)
    t1_us, t1_err_us, t1_is_f_decay = ge_time, _finite_or_none(errors.t1_us), False
    t1b_us = t1b_share = None
    shares = None if fit.f_parameters is None else f_mode_share(fit.parameters)
    if shares is not None:
        f_time, f_share = shares.f_decay_time_us, shares.share
        # Name the decays by population amplitude; at a tie the longer one is T1.
        t1_is_f_decay = f_share > 0.5 or (
            f_share == 0.5 and ge_time is not None and f_time > ge_time
        )
        if t1_is_f_decay:
            # The fit reports Fisher errors for g/e quantities only.
            t1_us, t1_err_us, t1b_us, t1b_share = f_time, None, ge_time, 1.0 - f_share
        else:
            t1b_us, t1b_share = f_time, f_share
    return ReadoutChainT1Analysis(
        t1_us=t1_us,
        t1_err_us=t1_err_us,
        t1_is_f_decay=t1_is_f_decay,
        thermal_e_population=(
            None
            if estimates.up_rate == 0
            else _finite_or_none(estimates.thermal_e_population)
        ),
        thermal_e_population_err=_finite_or_none(errors.thermal_e_population),
        thermal_e_upper95=fit.thermal_e_upper95,
        gamma_up=estimates.up_rate,
        gamma_up_err=_finite_or_none(errors.up_rate),
        gamma_down=estimates.down_rate,
        gamma_down_err=_finite_or_none(errors.down_rate),
        status=fit.status,
        residual_j=fit.residual_j,
        dof=fit.dof,
        residual_line=fit.residual_line,
        residual_warning=fit.residual_warning,
        f_parameters=fit.f_parameters,
        t1b_us=t1b_us,
        t1b_share=t1b_share,
        elapsed_s=fit.elapsed_s,
    )


def _finite_or_none(value: float) -> float | None:
    return value if isfinite(value) else None


def _estimate_line(
    label: str, value: float | None, error: float | None, unit: str
) -> str:
    if value is None:
        return f"{label}: not estimable"
    if error is None:
        return f"{label} = {value:.4g} {unit} (SE unavailable)"
    return f"{label} = {value:.4g} ± {error:.3g} {unit}"


def _population_line(summary: ReadoutChainT1Analysis) -> str:
    if summary.thermal_e_upper95 is not None:
        return f"Thermal e population ≤ {100 * summary.thermal_e_upper95:.4g} % (one-sided 95%)"
    if summary.gamma_up == 0:
        return "Thermal e population: one-sided 95% limit unavailable"
    pop, err = summary.thermal_e_population, summary.thermal_e_population_err
    return _estimate_line(
        "Thermal e population",
        None if pop is None else 100 * pop,
        None if err is None else 100 * err,
        "%",
    )


# Below this share of the population correlation the T1b decay reads as part
# of one exponential, so only T1 is shown (operator choice, 2026-12-06).
_T1B_MIN_SHARE = 0.05


def _shown_t1b(summary: ReadoutChainT1Analysis) -> tuple[float, float] | None:
    """Return (T1b in µs, T1b share 0–0.5) when the analysis reads as two decays."""
    share, t1b = summary.t1b_share, summary.t1b_us
    if share is None or t1b is None or share < _T1B_MIN_SHARE:
        return None
    return t1b, share


def _t1_line(summary: ReadoutChainT1Analysis) -> str:
    label = "T1 (f decay)" if summary.t1_is_f_decay else "T1"
    line = _estimate_line(label, summary.t1_us, summary.t1_err_us, "µs")
    shown = _shown_t1b(summary)
    if shown is None:
        return line
    t1b, share = shown
    mode = "g/e" if summary.t1_is_f_decay else "f"
    return f"{line}, T1b = {t1b:.3g} µs ({mode} decay, {100 * share:.0f}% of population correlation)"


def _annotate_fit(ax: Axes, summary: ReadoutChainT1Analysis) -> None:
    lines = [
        _t1_line(summary),
        _population_line(summary),
        _estimate_line("Up rate Γ↑", summary.gamma_up, summary.gamma_up_err, "1/µs"),
        _estimate_line(
            "Down rate Γ↓", summary.gamma_down, summary.gamma_down_err, "1/µs"
        ),
        f"Status: {summary.status_text}",
        f"J/dof = {summary.residual_j / summary.dof:.4g}",
    ]
    # Anchor below the axis label so the box cannot cover the data.
    ax.annotate(
        "\n".join(lines),
        xy=(0.5, 0),
        xycoords=ax.xaxis.label,
        xytext=(0, -10),
        textcoords="offset points",
        annotation_clip=False,
        ha="center",
        ma="left",
        va="top",
        fontsize=10,
        bbox={"boxstyle": "round", "facecolor": "white", "edgecolor": "0.6"},
    )


def _cycle_counts(data: NDArray[np.float64]) -> NDArray[np.int64]:
    cycles = data[:, _N90]
    return np.where(np.isnan(cycles), 0, cycles).astype(np.int64)
