from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated, Any, ClassVar, Literal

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
from zcu_tools.analysis.fitting.resonance import HangerDelayDiagnostics
from zcu_tools.analysis.fitting.resonance.two_pole import TwoPoleOptions, fit_two_pole
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.experiment import AxesSpec, Experiment
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.v2.runtime.run_acquire import RunOptions
from zcu_tools.experiment.v2.runtime.schedule import Schedule, SignalBuffer
from zcu_tools.experiment.v2.utils.round_zcu import sweep2array
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import (
    PulseReadout,
    Reset,
    SweepCfg,
    TimelineBuilder,
)

from zcu_lab.v2.onetone._shared import (
    FreqResult as FreqResult,
)
from zcu_lab.v2.onetone._shared import (
    linear_freqs,
)
from zcu_lab.v2.onetone.freq.two_pole_analysis import TwoPoleAnalysis, show_mixture_fit
from zcu_lab.v2.support import live_line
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
    """

    freq: float
    fwhm: float
    params: dict[str, Any]
    fit_quality: FitQuality
    delay_diagnostics: HangerDelayDiagnostics | None = None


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


class FreqExp(Experiment[FreqResult, FreqCfg]):
    Options: ClassVar[type[FreqAnalyzeOptions]] = FreqAnalyzeOptions

    # freq stores Hz on disk -> scale=1e6 (disk = memory * 1e6)
    AXES_SPEC: ClassVar[AxesSpec[FreqResult, FreqCfg]] = AxesSpec(
        axes=(AxesSpec.Axis("freqs", label="Frequency", unit="Hz", scale=1e6),),
        z=AxesSpec.Z("signals", label="Signal", unit="a.u."),
        result_type=FreqResult,
        cfg_type=FreqCfg,
        cfg_schema_version="3.0",
        tag="onetone/freq",
    )

    def run(self, config: FreqCfg, *, context: RunContext) -> FreqResult:
        """Measure the resonator response with linear or equal-phase frequency spacing.

        Reset, then pulse and read out at each hardware-swept frequency. Return
        hardware-rounded frequencies in MHz and mean complex IQ at each point;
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

        # 2. Preview resonance magnitude while preserving complex IQ for fitting.
        fig, ax = context.plots.subplots(num="measurement", layout="constrained")
        fig.suptitle("One-tone spectrum")
        ax.set(
            xlabel="Readout RF frequency (MHz)", ylabel="Magnitude of mean IQ (a.u.)"
        )
        line = live_line(ax)
        signals = SignalBuffer((len(freqs),))

        @context.plots.on_plot_thread
        def update(_: None) -> Iterable[Artist]:
            """Plot the cumulative mean IQ magnitude."""
            return line.set(freqs, freq_signal2real(signals.array))

        def show_round() -> bool:
            """Observe completed rounds without asking the acquisition to stop."""
            update(None)
            return False

        fig.show()
        # 3. Reset and measure each resonator frequency with the chosen spacing.
        with Schedule(signals, scope=context.scope) as sched:
            builder = TimelineBuilder(
                context.soccfg,
                reps=cfg.reps,
                relax_delay=cfg.relax_delay,
            )
            freq = (
                builder.add_sweep("freq", cfg.freq)
                if cfg.sampling_mode == "linear"
                else builder.add_table_sweep("freq", freqs.tolist())
            )
            if cfg.reset is not None:
                builder.emit(Reset("reset", cfg.reset))
            builder.emit(PulseReadout("readout", cfg.readout, freq=freq))
            sched.run_acquire(
                builder.build(),
                context.soc,
                rounds=cfg.rounds,
                options=RunOptions(stop_condition=show_round),
            )
        return FreqResult(freqs=freqs, signals=signals.array)

    def analyze(
        self,
        source: RunRecord[FreqCfg, FreqResult],
        options: FreqAnalyzeOptions,
        *,
        plots: Plots,
    ) -> FreqAnalysis | TwoPoleAnalysis:
        """Fit a Run's mean IQ using ``analyze_mean_spectrum`` without writeback."""
        return analyze_mean_spectrum(
            source.result.freqs, source.result.signals, options, plots=plots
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
    if type(options) is not FreqAnalyzeOptions:
        raise TypeError("FreqExp.analyze requires options from FreqExp.Options()")
    if options.fit_mode == "Two poles":
        return _analyze_two_pole(freqs, signals, options, plots=plots)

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
    fit_freqs, fit_signals = resonance_fit_window(freqs, signals)
    params = answer.params
    if "Qc" in params:
        HangerModel.visualize_fit(
            fit_freqs,
            fit_signals,
            params,
            figure=fig,
            fit_bg_amp_slope=options.fit_bg_amp_slope,
            fit_bg_phase_curvature=options.fit_bg_phase_curvature,
            magnitude_notes_outside=True,
            dense_model=True,
        )
    else:
        TransmissionModel.visualize_fit(
            fit_freqs,
            fit_signals,
            params,
            figure=fig,
            fit_bg_amp_slope=options.fit_bg_amp_slope,
            fit_bg_phase_curvature=options.fit_bg_phase_curvature,
            magnitude_notes_outside=True,
            dense_model=True,
        )
    quality = answer.fit_quality
    r2, rms = quality.r2, quality.normalized_residual_rms
    r2_text = "unavailable" if r2 is None else f"{r2:.4g}"
    rms_text = "unavailable" if rms is None else f"{rms:.3g}"
    fig.suptitle(
        f"One-tone spectrum · R² = {r2_text} · Normalized residual RMS = {rms_text}"
    )
    return FreqAnalysis(
        answer.freq,
        answer.fwhm,
        dict(params),
        quality,
        delay_diagnostics=answer.delay_diagnostics,
    )


def _analyze_two_pole(
    freqs: NDArray[np.float64],
    signals: NDArray[np.complex128],
    options: FreqAnalyzeOptions,
    *,
    plots: Plots,
) -> TwoPoleAnalysis:
    freqs, signals = resonance_fit_window(freqs, signals)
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
    fit = fit_two_pole(
        freqs,
        signals,
        TwoPoleOptions(
            model=model,
            fit_bg_amp_slope=options.fit_bg_amp_slope,
            fit_bg_phase_curvature=options.fit_bg_phase_curvature,
            edelay_branch_seed=options.edelay_branch_seed,
            edelay_max_search_radius=options.edelay_max_search_radius,
        ),
    )
    return show_mixture_fit(freqs, signals, fit, plots=plots)
