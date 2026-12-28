from __future__ import annotations

import logging
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Annotated, Any, ClassVar, Literal, Self

import numpy as np
from matplotlib.artist import Artist
from numpy.typing import NDArray
from pydantic import Field, model_validator
from pydantic.dataclasses import dataclass as pydantic_dataclass
from zcu_tools.analysis.fitting import (
    FitQuality,
    HangerModel,
    TransmissionModel,
    get_proper_model,
)
from zcu_tools.analysis.fitting.quality import iq_residual_j_per_dof
from zcu_tools.analysis.fitting.resonance import HangerDelayDiagnostics
from zcu_tools.analysis.fitting.resonance.two_pole import TwoPoleOptions, fit_two_pole
from zcu_tools.analysis.shot_uncertainty import (
    IQCovarianceError,
    iq_magnitude_sem,
    iq_mean_covariance,
)
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.datafile import Axis, DataArray, Variable
from zcu_tools.experiment import (
    BaseResult,
    DataMeta,
    Experiment,
    GroupedAxesSpec,
    GroupedLoadData,
    LoadedVariableData,
    RunSpec,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
    decode_product_sums,
    encode_product_sums,
)
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.v2.runtime import run_acquire_reduced
from zcu_tools.experiment.v2.runtime.schedule import Schedule, SignalBuffer
from zcu_tools.experiment.v2.utils.round_zcu import sweep2array
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import (
    PulseReadout,
    Reset,
    SweepCfg,
    TimelineBuilder,
)
from zcu_tools.program.v2.read_axes import IQ, ProductSums, product_sums

from zcu_lab.v2.onetone._shared import linear_freqs
from zcu_lab.v2.onetone.freq.two_pole_analysis import TwoPoleAnalysis, show_mixture_fit
from zcu_lab.v2.support import live_errorbar
from zcu_lab.v2.support.resonator import (
    ResonanceOptions,
    fit_resonance,
    resonance_fit_window,
)

SamplingMode = Literal["linear", "homophasal"]
FitMode = Literal["One pole", "Two poles"]


# ADR-0069: the core owns its analysis options; pole count is not a fitter setting.
@pydantic_dataclass(frozen=True)
class FreqAnalyzeOptions:
    """Settings for ``FreqExp.analyze``; construct with ``FreqExp.Options()``.

    ``fit_mode`` selects ``One pole`` (default) or ``Two poles``.
    ``model_type`` selects hanger (``hm``), transmission (``t``), or ``auto``
    (default), which uses the measured magnitude without changing pole count.
    ``fit_bg_amp_slope`` fits a slope in log amplitude and
    ``fit_bg_phase_curvature`` fits a quadratic phase term. Both default to False.

    Delay fields use µs (inverse MHz) and default to None. ``edelay`` fixes the
    delay for One pole; None leaves it free. ``edelay_branch_seed`` starts a
    free fit on a selected delay branch without fixing it. With no seed,
    ``edelay_max_search_radius`` caps the automatic search; None uses the
    fitter's default. Construction rejects invalid choices, nonnumeric or
    nonfinite delay values, and nonpositive radii with ValueError.
    """

    model_type: Literal["hm", "t", "auto"] = "auto"
    edelay: Annotated[float | None, Field(strict=True, allow_inf_nan=False)] = None
    fit_bg_amp_slope: bool = False
    fit_bg_phase_curvature: bool = False
    edelay_branch_seed: Annotated[
        float | None, Field(strict=True, allow_inf_nan=False)
    ] = None
    edelay_max_search_radius: Annotated[
        float | None, Field(gt=0, strict=True, allow_inf_nan=False)
    ] = None
    fit_mode: FitMode = "One pole"


@dataclass(frozen=True)
class FreqAnalysis:
    """Resonator center and width in MHz, model parameters and fit diagnostics.

    delay_diagnostics is None unless the projected hanger path ran.
    j_per_dof is the whitened residual sum per degree of freedom, or None
    without a usable mean covariance at every fitted frequency.
    """

    freq: float
    fwhm: float
    params: dict[str, Any]
    fit_quality: FitQuality
    delay_diagnostics: HangerDelayDiagnostics | None = None
    j_per_dof: float | None = field(default=None, kw_only=True)


def freq_signal2real(signals: NDArray[np.complex128]) -> NDArray[np.float64]:
    """Return IQ magnitude without changing the complex input."""
    return np.abs(signals)


def homophasal_freqs_from_sweep(
    sweep: SweepCfg,
    params: HomophasalSamplingCfg,
) -> NDArray[np.float64]:
    """Return MHz points equally spaced in resonator phase over the sweep bounds."""

    def theta_from_freq(freq: float) -> float:
        """Return the fitted resonator phase in radians at freq MHz."""
        return params.theta0 + 2.0 * np.arctan(
            2.0 * params.q_l * (1.0 - freq / params.r_f)
        )

    theta_start = theta_from_freq(sweep.start)
    theta_stop = theta_from_freq(sweep.stop)
    thetas = np.linspace(theta_start, theta_stop, sweep.expts, endpoint=True)
    freqs = params.r_f * (
        1.0 - np.tan((thetas - params.theta0) / 2.0) / (2.0 * params.q_l)
    )
    return np.asarray(freqs, dtype=np.float64)


def _ensure_distinct_homophasal_freqs(freqs: NDArray[np.float64]) -> None:
    if len(freqs) <= 1:
        return
    diffs = np.diff(freqs)
    if np.any(np.isclose(diffs, 0.0, rtol=1e-9, atol=1e-12)):
        raise ValueError(
            "homophasal frequency points collapse after hardware quantization. "
            "Increase the sweep span or reduce expts so adjacent points remain "
            "distinct on the hardware grid."
        )


def homophasal_sweep2array(
    sweep: SweepCfg,
    params: HomophasalSamplingCfg,
    round_info: dict[str, Any],
) -> NDArray[np.float64]:
    """Return hardware-rounded equal-phase MHz points; reject collapsed neighbors."""
    freqs = homophasal_freqs_from_sweep(sweep, params)
    rounded = sweep2array(freqs, "freq", round_info, allow_array=True)
    _ensure_distinct_homophasal_freqs(rounded)
    return rounded


class HomophasalSamplingCfg(ConfigBase):
    r_f: Annotated[float, FieldMeta(label="Resonance frequency", unit="MHz")]
    rf_w: Annotated[float, FieldMeta(label="Linewidth", unit="MHz")]
    theta0: Annotated[float, FieldMeta(label="Phase offset", unit="rad")]

    @model_validator(mode="after")
    def _validate_positive_fit_params(self) -> HomophasalSamplingCfg:
        if self.r_f <= 0.0:
            raise ValueError(f"r_f must be positive, got {self.r_f}")
        if self.rf_w <= 0.0:
            raise ValueError(f"rf_w must be positive, got {self.rf_w}")
        return self

    @property
    def q_l(self) -> float:
        return self.r_f / self.rf_w


class FreqCfg(ConfigBase):
    reset: Annotated[Reset.Cfg | None, FieldMeta(label="Reset")] = None
    readout: Annotated[
        PulseReadout.Cfg,
        FieldMeta(
            label="Readout",
            description="Set the pulse and ADC window used together at each frequency.",
        ),
    ]
    freq: Annotated[
        SweepCfg,
        FieldMeta(
            label="Readout RF frequency",
            unit="MHz",
            description="Enter the absolute readout RF sweep endpoints in MHz, not mixer offsets.",
        ),
    ]
    sampling_mode: Annotated[SamplingMode, FieldMeta(label="Sampling mode")] = "linear"
    homophasal: Annotated[
        HomophasalSamplingCfg | None, FieldMeta(label="Homophasal")
    ] = None

    reps: Annotated[
        int,
        FieldMeta(
            label="Reps",
            unit="count",
            description="Enter the shots per frequency in each averaging round.",
        ),
    ]
    rounds: Annotated[
        int,
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Enter how many times to repeat and average the entire sweep.",
        ),
    ] = 1
    relax_delay: Annotated[
        float,
        FieldMeta(
            label="Relax delay",
            unit="µs",
            decimals=3,
            description="Enter the relaxation wait in µs after each shot.",
        ),
    ]

    @model_validator(mode="after")
    def _validate_sampling_cfg(self) -> FreqCfg:
        if self.sampling_mode == "homophasal":
            if self.homophasal is None:
                raise ValueError(
                    "sampling_mode='homophasal' requires homophasal fit parameters"
                )
        elif self.homophasal is not None:
            raise ValueError(
                "homophasal fit parameters require sampling_mode='homophasal'"
            )
        return self


class FreqStats(ProductSums):
    """One offset-corrected, quadratic IQ readout per shot and frequency."""

    iq = IQ("readout", offset_corrected=True)


_TOTALS_META = DataMeta("IQ sums", dims=("Frequency",))


@dataclass(frozen=True)
class FreqResult(BaseResult):
    """Hardware frequencies in MHz (P,) and corrected IQ totals (P, 6).

    Each row holds N, sum I, sum Q, sum I², sum IQ and sum Q² across completed
    rounds. Missing points are NaN. Both arrays use float64.
    """

    freqs: Annotated[NDArray[np.float64], DataMeta("Frequency", unit="MHz")]
    sums: NDArray[np.float64]

    @property
    def stats(self) -> FreqStats:
        """Read the borrowed sums; reject the wrong feature width or dtype."""
        return FreqStats(self.sums)

    def save(self) -> dict[str, DataArray]:
        """Encode the actual sweep and same-batch totals, never a second mean."""
        _validate_sweep(self)
        return super().save() | encode_product_sums(self.stats, _TOTALS_META)

    @classmethod
    def load(cls, data: Mapping[str, DataArray], /, **custom_fields: object) -> Self:
        """Restore and validate the sweep and the ordered IQ feature totals."""
        stats = decode_product_sums(data, FreqStats, _TOTALS_META)
        result = super().load(data, sums=stats.sums, **custom_fields)
        _validate_sweep(result)
        return result


def _covariance(sums: NDArray[np.float64]) -> NDArray[np.float64]:
    """Keep estimable neighbors if centering loses precision at one point."""
    try:
        return iq_mean_covariance(sums)
    except IQCovarianceError:
        covariance = np.full((len(sums), 2, 2), np.nan)
        for index, row in enumerate(sums):
            try:
                covariance[index] = iq_mean_covariance(row)
            except IQCovarianceError as error:
                logging.warning(
                    "IQ covariance unavailable at point %d: %s", index, error
                )
        return covariance


class _MomentVariable(VariableSpec):
    """Reject lossy disk types before the normal memory-unit conversions."""

    def loaded_from_variable(
        self, variable: Variable, *, context: str
    ) -> LoadedVariableData:
        """Restore totals and axes; unlike ordinary spectra require exact disk dtypes."""
        if variable.values.dtype != self.z.dtype:
            raise ValueError(f"{context}: incorrect IQ sums dtype")
        # VariableSpec checks the axis count and reports the experiment and path.
        for axis, expected in zip(reversed(variable.axes), self.axes, strict=False):
            if axis.values.dtype != expected.dtype:
                raise ValueError(f"{context}: incorrect {axis.name} dtype")
        return super().loaded_from_variable(variable, context=context)


def _validate_sweep(result: FreqResult) -> None:
    """Validate the Native sweep in memory units before save and after load."""
    freqs = result.freqs
    if freqs.ndim != 1 or freqs.dtype != np.float64 or not np.isfinite(freqs).all():
        raise ValueError("Frequency must be a vector of finite float64 MHz samples")
    # Hardware rounding of a linear sweep can repeat a point but cannot reverse it.
    if np.any(freqs[1:] < freqs[:-1]) and np.any(freqs[1:] > freqs[:-1]):
        raise ValueError("Frequency must not change direction within a sweep")
    stats = result.stats
    if stats.shape != freqs.shape:
        raise ValueError("Frequency and IQ totals must have the same sweep shape")
    _covariance(stats.sums)


def _restore_freq(data: GroupedLoadData[FreqCfg]) -> FreqResult:
    """Build the narrow-sweep result from the loaded MHz axis and IQ sums."""
    saved = data.variable("sums")
    return FreqResult(freqs=saved.axes[-1], sums=saved.z)


def _mean_curve(result: FreqResult) -> Mapping[str, Variable]:
    """Project the sweep onto one mean-IQ versus Hz curve for Labber."""
    axis = Axis("Frequency", "Hz", result.freqs * 1e6)
    return {"data": Variable(result.stats.iq.mean, (axis,), "a.u.")}


class FreqExp(Experiment[FreqResult, FreqCfg]):
    Options: ClassVar[type[FreqAnalyzeOptions]] = FreqAnalyzeOptions

    RUN_SPEC: ClassVar[RunSpec[FreqResult, FreqCfg]] = RunSpec(
        tag="onetone/freq",
        result_type=FreqResult,
        cfg_type=FreqCfg,
        cfg_schema_version="3.0",
        labber_builder=_mean_curve,
        native_v3=GroupedAxesSpec(
            variables=(
                _MomentVariable(
                    variable="sums",
                    axes=(
                        VariableAxisSpec.generated_arange(label="Moment", unit=""),
                        VariableAxisSpec(
                            field_name="freqs", label="Frequency", unit="Hz", scale=1e6
                        ),
                    ),
                    z=VariableZSpec("sums", label="IQ sums", unit="", dtype=np.float64),
                ),
            ),
            result_type=FreqResult,
            cfg_type=FreqCfg,
            cfg_schema_version="3.0",
            tag="onetone/freq",
            result_builder=_restore_freq,
            result_validator=_validate_sweep,
        ),
    )

    def run(self, config: FreqCfg, *, context: RunContext) -> FreqResult:
        """Measure the resonator response with linear or equal-phase frequency spacing.

        Reset, then pulse and read out at each hardware-swept frequency. Return
        hardware-rounded frequencies in MHz and six corrected IQ sums per point;
        fitting this response gives the resonance frequency and linewidth.
        Homophasal sampling requires positive fit parameters and rejects points
        that collapse onto the same hardware frequency.
        """
        # 1. Resolve linear or equal-phase samples on the readout hardware grid.
        cfg = deepcopy(config)
        soccfg = context.soccfg
        if cfg.sampling_mode == "linear":
            freqs = linear_freqs(cfg.freq, cfg.readout, context=context)
        else:
            params = cfg.homophasal
            if params is None:
                raise ValueError("homophasal sampling requires fit parameters")
            freqs = homophasal_sweep2array(
                cfg.freq,
                params,
                {
                    "soccfg": soccfg,
                    "gen_ch": cfg.readout.gen_ch,
                    "ro_ch": cfg.readout.ro_ch,
                },
            )

        # 2. Reset and measure each frequency with the chosen spacing.
        builder = TimelineBuilder(
            context.soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay
        )
        freq = (
            builder.add_sweep("freq", cfg.freq)
            if cfg.sampling_mode == "linear"
            else builder.add_table_sweep("freq", freqs.tolist())
        )
        if cfg.reset is not None:
            builder.emit(Reset("reset", cfg.reset))
        builder.emit(PulseReadout("readout", cfg.readout, freq=freq))
        prog = builder.build()
        reducer = product_sums(prog, FreqStats.axes)

        # 3. Show the magnitude and shot SEM of each cumulative mean.
        fig, ax = context.plots.subplots(num="measurement", layout="constrained")
        fig.suptitle("One-tone spectrum")
        ax.set(
            xlabel="Readout RF frequency (MHz)", ylabel="Magnitude of mean IQ (a.u.)"
        )
        trace = live_errorbar(ax)

        @context.plots.on_plot_thread
        def update(sums: NDArray[np.float64]) -> tuple[Artist, ...]:
            mean = FreqStats(sums).iq.mean
            sem = iq_magnitude_sem(mean, _covariance(sums))
            return trace.set(freqs, freq_signal2real(mean), sem)

        fig.show()
        totals = SignalBuffer(
            (len(freqs), *reducer.feature_shape), dtype=np.float64, on_update=update
        )
        with Schedule(totals, scope=context.scope) as sched:
            run_acquire_reduced(
                sched,
                prog,
                context.soc,
                reducer=reducer,
                rounds=cfg.rounds,
            )
        return FreqResult(freqs=freqs, sums=totals.array)

    def analyze(
        self,
        source: RunRecord[FreqCfg, FreqResult],
        options: FreqAnalyzeOptions,
        *,
        plots: Plots,
    ) -> FreqAnalysis | TwoPoleAnalysis:
        """Fit a narrow sweep and draw IQ, phase and magnitude in plots["fit"].

        Use FreqExp.Options() and the MHz grid and float64 (P, 6) shot sums
        in source.result. Return the same one- or two-pole diagnostics as
        analyze_mean_spectrum, plus J/df if every interior mean can be whitened.

        Wrong options raise TypeError. Invalid grids, incompatible fit settings,
        wrong sum dtype or width, infinite totals, negative or fractional counts
        and negative squared sums at defined points raise ValueError. Numerical
        fit failures propagate. Given usable means, missing second moments, too
        few shots or failed covariance estimation omit the affected errors and
        prevent scoring, not fitting.
        """
        # 1. Derive the means from the same totals used for their uncertainties.
        result = source.result
        signals = result.stats.iq.mean

        # 2. Fit the interior samples and render the selected response.
        return _analyze_spectrum(
            result.freqs,
            signals,
            options,
            plots=plots,
            sums=result.sums,
        )


def analyze_mean_spectrum(
    freqs: NDArray[np.float64],
    signals: NDArray[np.complex128],
    options: FreqAnalyzeOptions,
    *,
    plots: Plots,
) -> FreqAnalysis | TwoPoleAnalysis:
    """Fit paired 1-D RF frequencies in MHz and mean complex IQ.

    Drop both endpoints and fit the finite, strictly monotonic interior grid.
    Use ``FreqExp.Options()`` to select the fit. Draw corrected IQ, phase and
    raw magnitude in the caller's ``plots`` under ``fit``. No shot statistics,
    Run creation or writeback is involved.

    One pole returns the center and FWHM in MHz, model parameters and fit
    diagnostics. Two poles returns the fitted response and shared width,
    with individual centers and weights only if the fit resolves them.
    One pole requires at least four interior points, or nine for the
    projected hanger fit. Two poles requires at least nine and a free delay.

    Raise TypeError before fitting if options is not a FreqAnalyzeOptions
    object. Invalid fit inputs or incompatible settings raise ValueError;
    numerical fitting failures propagate.
    """
    return _analyze_spectrum(freqs, signals, options, plots=plots, sums=None)


def _analyze_spectrum(
    freqs: NDArray[np.float64],
    signals: NDArray[np.complex128],
    options: FreqAnalyzeOptions,
    *,
    plots: Plots,
    sums: NDArray[np.float64] | None,
) -> FreqAnalysis | TwoPoleAnalysis:
    """Fit paired MHz and IQ data, draw the fit and return its diagnostics.

    Use sums on the same grid for shot errors and scoring, or None for
    mean-only data. Propagate invalid inputs and fit failures to the caller.
    """
    if type(options) is not FreqAnalyzeOptions:
        raise TypeError("FreqExp.analyze requires options from FreqExp.Options()")
    fit_freqs, fit_signals = resonance_fit_window(freqs, signals)
    # Match the paired fit window on both statistics arrays.
    interior = slice(1, -1)
    mean_covariance = None if sums is None else _covariance(sums)[interior]
    # Two shots allow a projected SEM but cannot span both centered quadratures.
    enough_shots = sums is not None and bool(
        np.all(FreqStats(sums).iq.count[interior] >= 3)
    )
    if options.fit_mode == "Two poles":
        return _analyze_two_pole(
            fit_freqs,
            fit_signals,
            options,
            plots=plots,
            mean_covariance=mean_covariance,
            enough_shots=enough_shots,
        )

    answer = fit_resonance(
        freqs,
        signals,
        ResonanceOptions(
            model_type=options.model_type,
            edelay=options.edelay,
            fit_bg_amp_slope=options.fit_bg_amp_slope,
            fit_bg_phase_curvature=options.fit_bg_phase_curvature,
            edelay_branch_seed=options.edelay_branch_seed,
            edelay_max_search_radius=options.edelay_max_search_radius,
        ),
        project_hanger=True,
    )

    fig, _ = plots.subplots(num="fit", figsize=(9, 8))
    fig.clear()
    params = answer.params
    predicted = None
    if "Qc" in params:
        if enough_shots:
            predicted = HangerModel.calc_signals(fit_freqs, **params)
        HangerModel.visualize_fit(
            fit_freqs,
            fit_signals,
            params,
            mean_covariance=mean_covariance,
            figure=fig,
            fit_bg_amp_slope=options.fit_bg_amp_slope,
            fit_bg_phase_curvature=options.fit_bg_phase_curvature,
            magnitude_notes_outside=True,
            dense_model=True,
        )
    else:
        if enough_shots:
            predicted = TransmissionModel.calc_signals(fit_freqs, **params)
        TransmissionModel.visualize_fit(
            fit_freqs,
            fit_signals,
            params,
            mean_covariance=mean_covariance,
            figure=fig,
            fit_bg_amp_slope=options.fit_bg_amp_slope,
            fit_bg_phase_curvature=options.fit_bg_phase_curvature,
            magnitude_notes_outside=True,
            dense_model=True,
        )
    quality = answer.fit_quality
    score = None
    if mean_covariance is not None and predicted is not None:
        score = iq_residual_j_per_dof(
            fit_signals - predicted,
            mean_covariance,
            fitted_reals=len(quality.relative_parameter_errors),
        )
    r2, rms = quality.r2, quality.normalized_residual_rms
    r2_text = "unavailable" if r2 is None else f"{r2:.4g}"
    rms_text = "unavailable" if rms is None else f"{rms:.3g}"
    title = f"One-tone spectrum · R² = {r2_text} · Normalized residual RMS = {rms_text}"
    if mean_covariance is not None:
        title += "\nJ/df unavailable" if score is None else f"\nJ/df = {score:.4g}"
    fig.suptitle(title)
    return FreqAnalysis(
        answer.freq,
        answer.fwhm,
        dict(params),
        quality,
        delay_diagnostics=answer.delay_diagnostics,
        j_per_dof=score,
    )


def _analyze_two_pole(
    freqs: NDArray[np.float64],
    signals: NDArray[np.complex128],
    options: FreqAnalyzeOptions,
    *,
    plots: Plots,
    mean_covariance: NDArray[np.float64] | None,
    enough_shots: bool,
) -> TwoPoleAnalysis:
    """Fit the interior MHz/IQ pairs and plot the total and any resolved poles.

    Use the aligned mean covariance for errors and score only resolved fits
    with enough shots. Reject fixed delay and propagate fit failures.
    """
    if options.edelay is not None:
        raise ValueError(
            "Two poles requires a free electrical delay; use a branch seed"
        )
    model = options.model_type
    if model == "auto":
        if signals.size == 0:
            raise ValueError("Two poles requires interior IQ samples")
        model = (
            "hm" if isinstance(get_proper_model(freqs, signals), HangerModel) else "t"
        )
    fit_options = TwoPoleOptions(
        model=model,
        fit_bg_amp_slope=options.fit_bg_amp_slope,
        fit_bg_phase_curvature=options.fit_bg_phase_curvature,
        edelay_branch_seed=options.edelay_branch_seed,
        edelay_max_search_radius=options.edelay_max_search_radius,
    )
    fit = fit_two_pole(freqs, signals, fit_options)
    score = None
    if fit.resolved and mean_covariance is not None and enough_shots:
        score = iq_residual_j_per_dof(
            signals - fit.predict(freqs),
            mean_covariance,
            fitted_reals=fit_options.fitted_reals,
        )
    return show_mixture_fit(
        freqs,
        signals,
        fit,
        plots=plots,
        mean_covariance=mean_covariance,
        j_per_dof=score,
    )
