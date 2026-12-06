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
from zcu_tools.analysis.readout_chain_model import expected_n90
from zcu_tools.analysis.readout_chain_stats import n90_sums
from zcu_tools.analysis.round_uncertainty import round_sem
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
# Each buffer row contains N90, cycle count, then the sum, sum of squares, and
# count of finite round correlations. The last three columns are live only.
_ACQUISITION_COLUMNS = _N90 + 4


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
        description="g/e relaxation time in µs; null if not estimable."
    )
    t1_err_us: float | None = Field(
        description="T1 standard error in µs; null if not estimable."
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
        each wait. Accumulate sums and counts over completed rounds only. The
        plot uses round-to-round scatter for the error bars. Timing, acquisition
        and invalid sweep errors propagate; cancellation keeps completed rounds.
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
        ax.set(
            title="Readout-chain T1",
            xlabel="Wait τ (µs)",
            ylabel="Correlation of the reads around the wait, r(τ)",
        )
        viewer = live_errorbar(ax, connect=False, capsize=3, label="Measured")
        ax.legend()

        @context.plots.on_plot_thread
        def update(data: NDArray[np.float64]) -> tuple[Artist, ...]:
            correlation = readout_chain_correlation(data[:, :_N90], _cycle_counts(data))
            totals, squares, counts = data[:, _N90 + 1 :].T
            return viewer.set(
                delays, correlation.values, round_sem(totals, squares, counts)
            )

        fig.show()

        def round_sums(shots: ShotIQ, mask: NDArray[np.bool_]) -> NDArray[np.float64]:
            if not mask.all():
                raise ValueError("Readout-chain acquisition requires unmasked cycles")
            reads = shots[cfg.readout.ro_ch]
            points, cycles = reads.shape[:2]
            sums = n90_sums(reads.reshape(points, cycles, _SEGMENTS, 2, 2))
            counts = np.full(points, cycles, dtype=np.int64)
            correlation = readout_chain_correlation(sums, counts).values
            finite = np.isfinite(correlation)
            values = np.where(finite, correlation, 0.0)
            return np.column_stack((sums, counts, values, values**2, finite)).astype(
                np.float64, copy=False
            )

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
        not needed. The error bars are sampling errors under the fitted model.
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
        model_means = expected_n90(dense, fit.parameters)
        # On the measured axis, mean N90 is equivalent to a sum over one cycle.
        model = readout_chain_correlation(
            model_means, np.ones(dense.size, dtype=np.int64), axis=measured.axis
        )

        fig, ax = plots.subplots(num="fit", figsize=(12, 9))
        ax.set(
            title="Readout-chain T1 · Analyze",
            xlabel="Wait τ (µs)",
            ylabel="Correlation of the reads around the wait, r(τ)",
        )
        if sem is None:
            ax.plot(waits, measured.values[acquired], "o", color="C0", label="Measured")
        else:
            viewer = live_errorbar(ax, connect=False, capsize=3, label="Measured")
            viewer.set(waits, measured.values[acquired], sem)
        ax.plot(
            dense,
            model.values,
            "-",
            color="C1",
            label="Model from joint fit of 90 statistics",
        )
        ax.legend(loc="upper right")
        _annotate_fit(ax, summary)
        fig.show()
        return summary


def _analysis_summary(fit: ColdReadoutChainFit) -> ReadoutChainT1Analysis:
    estimates, errors = fit.estimates, fit.standard_errors
    return ReadoutChainT1Analysis(
        t1_us=_finite_or_none(estimates.t1_us),
        t1_err_us=_finite_or_none(errors.t1_us),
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


def _annotate_fit(ax: Axes, summary: ReadoutChainT1Analysis) -> None:
    lines = [
        _estimate_line("T1", summary.t1_us, summary.t1_err_us, "µs"),
        _population_line(summary),
        _estimate_line("Up rate Γ↑", summary.gamma_up, summary.gamma_up_err, "1/µs"),
        _estimate_line(
            "Down rate Γ↓", summary.gamma_down, summary.gamma_down_err, "1/µs"
        ),
        f"Status: {summary.status_text}",
        f"Residual J = {summary.residual_j:.4g} (dof {summary.dof}, line {summary.residual_line:.4g})",
        f"Fit time = {summary.elapsed_s:.3g} s",
    ]
    if summary.f_parameters is not None:
        lines.extend(_f_lines(summary.f_parameters))
    # Reserve room in the lower corner without imposing a fixed correlation range.
    low, high = ax.get_ylim()
    ax.set_ylim(bottom=low - 0.04 * len(lines) * (high - low))
    ax.text(
        0.02,
        0.03,
        "\n".join(lines),
        transform=ax.transAxes,
        va="bottom",
        bbox={"boxstyle": "round", "facecolor": "white", "edgecolor": "0.6"},
    )


def _f_lines(f: ReadoutChainFParameters) -> list[str]:
    def numbers(values: tuple[float, ...]) -> str:
        return ", ".join(f"{value:.3g}" for value in values)

    return [
        f"f center (I, Q) = ({numbers(f.iq)}), width = {f.sigma:.3g} (recorded IQ)",
        "Readout transitions in order g→f, e→f, f→g, f→e:",
        f"  Rate × duration = ({numbers(f.during_readout)})",
        f"  Post-readout probability = ({numbers(f.after_readout)})",
        f"f→g, f→e wait decay rates = ({numbers(f.wait_decay_rates)}) 1/µs",
    ]


def _cycle_counts(data: NDArray[np.float64]) -> NDArray[np.int64]:
    cycles = data[:, _N90]
    return np.where(np.isnan(cycles), 0, cycles).astype(np.int64)
