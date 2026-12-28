from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated, ClassVar

import numpy as np
from numpy.typing import NDArray
from zcu_tools.analysis.fitting import (
    FitTrace,
    ParameterSpec,
    SharedFitResult,
    fit_shared,
    fitlor,
    lorfunc,
)
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.experiment import AxesSpec, BaseResult, DataMeta, Experiment, RunSpec
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.v2.runtime import run_acquire
from zcu_tools.experiment.v2.runtime.schedule import Schedule, SignalBuffer
from zcu_tools.experiment.v2.utils.round_zcu import sweep2array
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import (
    Pulse,
    Readout,
    Reset,
    SweepCfg,
    TimelineBuilder,
)
from zcu_tools.utils.process import rotate2real

from zcu_lab.v2.support import live_heatmap
from zcu_lab.v2.support.resonance import get_resonance_freq

_PREPARATION_STATES = (0, 1)


@dataclass(frozen=True)
class CKP_Result(BaseResult):
    """Probe frequencies in MHz and mean IQ shaped (2, Nres_freq, Nqub_freq).

    The fixed state axis labels nominal ground/excited preparations as 0/1,
    not independently measured state populations.
    """

    res_freqs: Annotated[
        NDArray[np.float64], DataMeta("Resonator Frequency", unit="MHz")
    ]
    qub_freqs: Annotated[NDArray[np.float64], DataMeta("Qubit Frequency", unit="MHz")]
    signals: Annotated[
        NDArray[np.complex128],
        DataMeta(
            "data",
            dims=("Initial State", "Resonator Frequency", "Qubit Frequency"),
            unit="a.u.",
        ),
    ]
    preparation: Annotated[tuple[int, ...], DataMeta("Initial State")] = (
        _PREPARATION_STATES
    )

    def __post_init__(self) -> None:
        if self.preparation != _PREPARATION_STATES:
            raise ValueError("Preparation coordinate must be (0, 1)")


@dataclass(frozen=True)
class CKPAnalysis:
    """Dispersive chi, resonator linewidth kappa and resonance estimate, all in MHz."""

    chi: float
    kappa: float
    res_freq: float


def ckp_signal2real(signals: NDArray[np.complex128]) -> NDArray[np.float64]:
    """Convert mean complex IQ to the real contrast used by live and analysis plots."""
    amps = rotate2real(signals).real
    max_amp = np.nanmax(amps, axis=2, keepdims=True)
    min_amp = np.nanmin(amps, axis=2, keepdims=True)
    return (amps - min_amp) / np.clip(max_amp - min_amp, 1e-12, None)


@dataclass(frozen=True)
class _ResonanceTrace:
    """Extracted qubit centers paired with resonator drive frequencies in MHz."""

    res_freqs: NDArray[np.float64]
    """One-dimensional resonator drive coordinates for the extracted centers."""
    qub_freqs: NDArray[np.float64]
    """One-dimensional qubit center frequencies aligned with res_freqs."""


def _fit_resonance_traces(
    g_trace: _ResonanceTrace,
    e_trace: _ResonanceTrace,
) -> SharedFitResult:
    """Jointly fit ground/excited traces; fitting errors propagate to the caller.

    Each trace pairs resonator drive frequencies with extracted qubit centers
    in MHz. Independent Lorentzian fits seed shared baseline, scale and width;
    each state's center stays local and both slopes are zero. Return the shared
    fit without plotting or changing either trace.
    """
    # y0, slope, yscale, x0, gamma
    fixedparams: list[float | None] = [None] * 5
    fixedparams[1] = 0.0  # fix slope to 0

    g_params, _ = fitlor(g_trace.res_freqs, g_trace.qub_freqs, fixedparams=fixedparams)
    e_params, _ = fitlor(e_trace.res_freqs, e_trace.qub_freqs, fixedparams=fixedparams)

    y0 = 0.5 * (e_params[0] + g_params[0])
    yscale = 0.5 * (e_params[2] + g_params[2])
    gamma = 0.5 * (e_params[4] + g_params[4])

    return fit_shared(
        traces=(
            FitTrace(
                g_trace.res_freqs,
                g_trace.qub_freqs,
                lorfunc,
                ("baseline", "g_slope", "scale", "g_res_freq", "width"),
            ),
            FitTrace(
                e_trace.res_freqs,
                e_trace.qub_freqs,
                lorfunc,
                ("baseline", "e_slope", "scale", "e_res_freq", "width"),
            ),
        ),
        parameters=(
            ParameterSpec("baseline", y0),
            ParameterSpec("g_slope", 0.0, fixed=True),
            ParameterSpec("e_slope", 0.0, fixed=True),
            ParameterSpec("scale", yscale),
            ParameterSpec(
                "g_res_freq",
                g_params[3],
                limits=(float(g_trace.res_freqs.min()), float(g_trace.res_freqs.max())),
            ),
            ParameterSpec(
                "e_res_freq",
                e_params[3],
                limits=(float(e_trace.res_freqs.min()), float(e_trace.res_freqs.max())),
            ),
            ParameterSpec("width", gamma, limits=(0.0, None)),
        ),
    )


def _plot_resonance_maps(
    result: CKP_Result,
    analysis: CKPAnalysis,
    fit_result: SharedFitResult,
    g_trace: _ResonanceTrace,
    e_trace: _ResonanceTrace,
    *,
    plots: Plots,
) -> None:
    """Publish ground/excited resonance maps and joint-fit curves in plots.

    Pass saved map axes/IQ, the MHz summary, its shared fit and the two
    extracted center traces in MHz. Recompute normalized amplitudes and
    display uncertainties from the already validated fit covariance. Return
    None; only the two-panel fit figure changes, not the input data.
    """
    amps = ckp_signal2real(result.signals)
    chi_variance = fit_result.projected_variance(
        {"g_res_freq": -0.5, "e_res_freq": 0.5}
    )
    kappa_variance = fit_result.projected_variance({"width": 2.0})
    chi_err = np.sqrt(max(0.0, chi_variance))
    kappa_err = np.sqrt(max(0.0, kappa_variance))

    res_freqs, qub_freqs = result.res_freqs, result.qub_freqs
    g_res_freqs, g_qub_freqs = g_trace.res_freqs, g_trace.qub_freqs
    e_res_freqs, e_qub_freqs = e_trace.res_freqs, e_trace.qub_freqs
    chi, kappa, res_freq = analysis.chi, analysis.kappa, analysis.res_freq
    baseline, scale, width = (
        fit_result.values["baseline"],
        fit_result.values["scale"],
        fit_result.values["width"],
    )
    g_freq, e_freq = fit_result.values["g_res_freq"], fit_result.values["e_res_freq"]
    g_params = (baseline, 0.0, scale, g_freq, width)
    e_params = (baseline, 0.0, scale, e_freq, width)
    dense = np.linspace(float(res_freqs.min()), float(res_freqs.max()), 240)
    g_fit_freqs = lorfunc(dense, *g_params)
    e_fit_freqs = lorfunc(dense, *e_params)

    fig, _ = plots.subplots(
        num="fit", nrows=2, figsize=(8, 7), sharex=True, layout="constrained"
    )
    fig.suptitle(
        "CKP spectroscopy\n"
        f"χ/2π = {chi:.4g} ± {chi_err:.2g} MHz · κ/2π = {kappa:.4g} ± {kappa_err:.2g} MHz\n"
        f"Resonator drive estimate = {res_freq:.6g} MHz · Fit EDM = {fit_result.diagnostics.edm:.3g}"
    )
    for branch, ax in enumerate(fig.axes):
        preparation, color, rx, qy, model, center = (
            ("No π pulse", "C0", g_res_freqs, g_qub_freqs, g_fit_freqs, g_freq)
            if branch == 0
            else ("With π pulse", "C3", e_res_freqs, e_qub_freqs, e_fit_freqs, e_freq)
        )
        ax.set(
            ylabel="Qubit probe RF frequency (MHz)",
            title=f"{preparation} · Fit center {center:.6g} MHz",
        )
        ax.grid(False)
        (image,) = live_heatmap(ax, uniform=False, clim=(0, 1), cmap="viridis").set(
            res_freqs, qub_freqs, amps[branch]
        )
        fig.colorbar(
            image, ax=ax, label="Row-normalized IQ projection (a.u.)", ticks=(0, 0.5, 1)
        )
        ax.plot(
            rx,
            qy,
            "o",
            color="white",
            markeredgecolor="0.2",
            markersize=4,
            label="Measured ridge centers",
        )
        ax.plot(dense, model, color=color, label="Shared fit")
        ax.axvline(center, color=color, linestyle=":")
        ax.axvline(res_freq, color="0.25", linestyle="--", label="Resonator estimate")
        # Leave room for the shared x label above the lower legend.
        legend_y = -0.23 if branch == 1 else -0.13
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, legend_y), ncols=3)
    fig.axes[1].set_xlabel("Resonator drive RF frequency (MHz)")


class CKP_Cfg(ConfigBase):
    reset: Annotated[Reset.Cfg | None, FieldMeta(label="Reset")] = None
    pi_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit π preparation pulse",
            description="Fill in the calibrated π pulse used only for the nominal excited-state map.",
        ),
    ]
    res_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Resonator Drive Pulse",
            description="Fill in the cavity drive applied alongside the qubit probe; the RF sweep sets its carrier.",
        ),
    ]
    qub_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit Probe Pulse",
            description="Fill in the spectroscopy pulse applied during the resonator drive.",
        ),
    ]
    readout: Annotated[Readout.Cfg, FieldMeta(label="Readout")]
    res_freq: Annotated[
        SweepCfg,
        FieldMeta(
            label="Resonator drive RF frequency",
            unit="MHz",
            description="Fill in the cavity drive RF endpoints (MHz) and sample count.",
        ),
    ]
    qub_freq: Annotated[
        SweepCfg,
        FieldMeta(
            label="Qubit probe RF frequency",
            unit="MHz",
            description="Fill in the qubit probe RF endpoints (MHz) and sample count.",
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


class CKP_Exp(Experiment[CKP_Result, CKP_Cfg]):
    RUN_SPEC: ClassVar[RunSpec[CKP_Result, CKP_Cfg]] = RunSpec(
        tag="twotone/ge/ckp",
        result_type=CKP_Result,
        cfg_type=CKP_Cfg,
        cfg_schema_version="3.0",
        labber_variables=("data",),
        native_v3=AxesSpec(
            axes=(
                AxesSpec.Axis(
                    "qub_freqs",
                    label="Qubit Frequency",
                    unit="Hz",
                    scale=1e6,
                    dtype=np.float64,
                ),
                AxesSpec.Axis(
                    "res_freqs",
                    label="Resonator Frequency",
                    unit="Hz",
                    scale=1e6,
                    dtype=np.float64,
                ),
                AxesSpec.Axis(
                    values=_PREPARATION_STATES,
                    label="Initial State",
                    unit="None",
                    dtype=np.int64,
                ),
            ),
            z=AxesSpec.Z("signals", label="Signal", unit="a.u.", dtype=np.complex128),
            result_type=CKP_Result,
            cfg_type=CKP_Cfg,
            cfg_schema_version="3.0",
            tag="twotone/ge/ckp",
        ),
    )

    def run(
        self,
        cfg: CKP_Cfg,
        *,
        context: RunContext,
    ) -> CKP_Result:
        """Map qubit resonance versus resonator drive frequency for two preparations.

        Reset and omit/apply the pi pulse for nominal ground/excited states.
        Start resonator and qubit probes together, wait for both to finish,
        then read out. The FPGA sweeps both probe frequencies. Return mean
        complex IQ on the (state, resonator frequency, qubit frequency) grid;
        the two resonance curves constrain chi, kappa and resonator frequency.
        """
        # 1. Prepare the two hardware frequency grids and one map per preparation.
        cfg = deepcopy(cfg)
        soc, soccfg = context.soc, context.soccfg

        res_freq_sweep = cfg.res_freq
        qub_freq_sweep = cfg.qub_freq

        res_freqs = sweep2array(
            res_freq_sweep,
            "freq",
            {"soccfg": soccfg, "gen_ch": cfg.res_pulse.ch},
        )
        qub_freqs = sweep2array(
            qub_freq_sweep,
            "freq",
            {"soccfg": soccfg, "gen_ch": cfg.qub_pulse.ch},
        )

        # 2. Compare ground- and excited-prepared resonance maps as the grid fills.
        figure, _ = context.plots.subplots(
            num="measurement",
            nrows=2,
            figsize=(8, 7),
            sharex=True,
            layout="constrained",
        )
        figure.suptitle("CKP spectroscopy")
        ax_ground, ax_excited = figure.axes
        ground = live_heatmap(ax_ground, uniform=False, clim=(0, 1), cmap="viridis")
        excited = live_heatmap(ax_excited, uniform=False, clim=(0, 1), cmap="viridis")
        for ax, heatmap, prep in zip(
            figure.axes, (ground, excited), ("No π pulse", "With π pulse"), strict=True
        ):
            ax.set(ylabel="Qubit probe RF frequency (MHz)", title=prep)
            ax.grid(False)
            (image,) = heatmap.set(
                res_freqs, qub_freqs, np.full((len(res_freqs), len(qub_freqs)), np.nan)
            )
            figure.colorbar(
                image,
                ax=ax,
                label="Row-normalized IQ projection (a.u.)",
                ticks=(0, 0.5, 1),
            )
        ax_excited.set_xlabel("Resonator drive RF frequency (MHz)")

        @context.plots.on_plot_thread
        def plot_fn(data: NDArray[np.complex128]):
            """Refresh the measurement artists from the current acquired data."""
            real_signal = ckp_signal2real(data)
            return (
                *ground.set(res_freqs, qub_freqs, real_signal[0]),
                *excited.set(res_freqs, qub_freqs, real_signal[1]),
            )

        figure.show()

        signals_buffer = SignalBuffer(
            (2, len(res_freqs), len(qub_freqs)),
            on_update=plot_fn,
        )

        # 3. Acquire both preparations and the full frequency grid in one program.
        with Schedule(signals_buffer, scope=context.scope) as sched:
            builder = TimelineBuilder(
                soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay
            )
            builder.add_loop("ge", 2)
            res_freq = builder.add_sweep("res_freq", cfg.res_freq)
            qub_freq = builder.add_sweep("qub_freq", cfg.qub_freq)
            if cfg.reset is not None:
                builder.emit(Reset("reset", cfg.reset))
            with (
                builder.branch(by="ge", align_timeline=False) as cases,
                cases.case(1),
            ):
                builder.emit(Pulse("pi_pulse", cfg.pi_pulse))
            builder.fork("default", into=["resonator", "qubit"])
            builder.emit(
                Pulse("res_pulse", cfg.res_pulse, freq=res_freq), timeline="resonator"
            )
            builder.emit(
                Pulse("qub_pulse", cfg.qub_pulse, freq=qub_freq), timeline="qubit"
            )
            builder.join("resonator", "qubit", into="default")
            builder.emit(Readout("readout", cfg.readout))
            run_acquire(sched, builder.build(), soc, rounds=cfg.rounds)

        return CKP_Result(
            res_freqs=res_freqs,
            qub_freqs=qub_freqs,
            signals=signals_buffer.array,
        )

    def analyze(
        self,
        source: RunRecord[CKP_Cfg, CKP_Result],
        options: None,
        *,
        plots: Plots,
    ) -> CKPAnalysis:
        """Joint-fit both resonance curves to infer chi, kappa and resonator frequency.

        Extract Lorentzian qubit centers at each resonator frequency, then
        fit both preparation curves with shared parameters. Return MHz values
        and publish ``fit``. Raise RuntimeError if no finite IQ exists, fewer
        than five centers survive per state, or the shared fit/covariance is
        invalid. ``options`` is None; source cfg is not needed.
        """
        # 1. Infer chi, kappa and readout frequency from jointly fitted state-dependent ridges.
        del options
        result = source.result

        res_freqs = result.res_freqs
        qub_freqs = result.qub_freqs
        signals = result.signals
        if not np.any(np.isfinite(signals)):
            raise RuntimeError("CKP analysis requires finite signal data")
        amps = ckp_signal2real(signals)

        g_res_freqs, g_qub_freqs = get_resonance_freq(res_freqs, qub_freqs, amps[0])
        e_res_freqs, e_qub_freqs = get_resonance_freq(res_freqs, qub_freqs, amps[1])
        if g_res_freqs.size < 5 or e_res_freqs.size < 5:
            raise RuntimeError(
                "CKP resonance extraction requires at least five finite points per state"
            )

        g_trace = _ResonanceTrace(res_freqs=g_res_freqs, qub_freqs=g_qub_freqs)
        e_trace = _ResonanceTrace(res_freqs=e_res_freqs, qub_freqs=e_qub_freqs)
        fit_result = _fit_resonance_traces(g_trace=g_trace, e_trace=e_trace)
        diagnostics = fit_result.diagnostics
        if not diagnostics.valid or not diagnostics.covariance_accurate:
            raise RuntimeError(
                "CKP shared fit is invalid "
                f"(EDM={diagnostics.edm:.6g}, "
                f"covariance_accurate={diagnostics.covariance_accurate})"
            )

        width = fit_result.values["width"]
        g_freq = fit_result.values["g_res_freq"]
        e_freq = fit_result.values["e_res_freq"]
        chi = abs(e_freq - g_freq) / 2
        kappa = 2.0 * width

        res_freq = (g_freq + e_freq) / 2
        if kappa < 2 * chi:
            res_freq += np.sqrt(chi**2 - (kappa / 2) ** 2) * np.sign(e_freq - g_freq)

        analysis = CKPAnalysis(chi, kappa, res_freq)

        # 2. Reject invalid derived covariance before creating the fit figure.
        chi_variance = fit_result.projected_variance(
            {"g_res_freq": -0.5, "e_res_freq": 0.5}
        )
        kappa_variance = fit_result.projected_variance({"width": 2.0})
        if (
            not np.isfinite(chi_variance)
            or not np.isfinite(kappa_variance)
            or chi_variance < -1e-12
            or kappa_variance < -1e-12
        ):
            raise RuntimeError("CKP shared fit produced invalid derived covariance")

        # 3. Assess the shared resonance model against both preparation maps.
        _plot_resonance_maps(
            result=result,
            analysis=analysis,
            fit_result=fit_result,
            g_trace=g_trace,
            e_trace=e_trace,
            plots=plots,
        )
        return analysis
