from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated, Any, ClassVar

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator
from numpy.typing import NDArray
from pydantic.dataclasses import dataclass as validated_dataclass
from zcu_tools.analysis.fitting.resonance import (
    HangerModel,
    find_edelay_branch,
    fit_edelay,
    get_proper_model,
    normalize_signal,
)
from zcu_tools.analysis.fitting.resonance.base import remove_background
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
    PulseReadout,
    Reset,
    SweepCfg,
    TimelineBuilder,
)

from zcu_lab.v2.support import live_line

_PREPARATION_STATES = (0, 1)


@dataclass(frozen=True)
class DispersiveResult(BaseResult):
    """Readout frequencies in MHz and mean IQ shaped (2, Nfreq).

    The fixed branch axis labels 0/1 without/with the qubit preparation pulse;
    these labels do not certify pure ground/excited populations.
    """

    freqs: Annotated[NDArray[np.float64], DataMeta("Frequency", unit="MHz")]
    signals: Annotated[
        NDArray[np.complex128],
        DataMeta("data", dims=("Amplitude", "Frequency"), unit="a.u."),
    ]
    preparation: Annotated[tuple[int, ...], DataMeta("Amplitude")] = _PREPARATION_STATES

    def __post_init__(self) -> None:
        if self.preparation != _PREPARATION_STATES:
            raise ValueError("Preparation coordinate must be (0, 1)")


@validated_dataclass(frozen=True)
class DispersiveAnalyzeOptions:
    """Choose whether both resonance fits allow an amplitude-background slope."""

    fit_bg_amp_slope: Annotated[
        bool, FieldMeta(label="Fit background amplitude slope")
    ] = False


@dataclass(frozen=True)
class DispersiveAnalysis:
    """Half the absolute resonance separation and mean FWHM, both in MHz."""

    chi: float
    avg_fwhm: float


class DispersiveCfg(ConfigBase):
    reset: Annotated[Reset.Cfg | None, FieldMeta(label="Reset")] = None
    init_pulse: Annotated[Pulse.Cfg | None, FieldMeta(label="Initial pulse")] = None
    qub_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit π preparation pulse",
            description="Fill in the calibrated π pulse used only for the nominal excited-state spectrum.",
        ),
    ]
    readout: Annotated[
        PulseReadout.Cfg,
        FieldMeta(
            label="Readout",
            description="Fill in the resonator probe and ADC readout used in both preparations; the RF sweep sets the carrier.",
        ),
    ]
    freq: Annotated[
        SweepCfg,
        FieldMeta(
            label="Readout RF frequency",
            unit="MHz",
            description="Fill in RF endpoints in MHz spanning both resonator responses.",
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


def _plot_circle_fit(
    ax: Axes,
    freqs: NDArray[np.float64],
    signals: NDArray[np.complex128],
    params_dict: dict[str, Any],
    color: str,
    label: str,
) -> None:
    """Plot the background-corrected normalized IQ trace and fitted circle."""
    corrected = remove_background(
        freqs,
        signals,
        freq=params_dict["freq"],
        edelay=params_dict["edelay"],
        bg_amp_slope=params_dict["bg_amp_slope"],
    )
    norm_signals, norm_circle_params = normalize_signal(
        corrected, params_dict["circle_params"], params_dict["a0"]
    )
    norm_xc, norm_yc, norm_r0 = norm_circle_params

    ax.plot(
        norm_signals.real,
        norm_signals.imag,
        color=color,
        marker=".",
        markersize=1,
        label=label,
    )
    ax.add_patch(Circle((norm_xc, norm_yc), norm_r0, fill=False, color=color))
    ax.plot([norm_xc, 1], [norm_yc, 0], "kx--")
    ax.axhline(0, color="k", linestyle="--")
    ax.set_aspect("equal")
    ax.set(
        xlabel="Normalized in-phase IQ (a.u.)",
        ylabel="Normalized quadrature IQ (a.u.)",
        title=label,
    )


class DispersiveExp(Experiment[DispersiveResult, DispersiveCfg]):
    Options: ClassVar[type[DispersiveAnalyzeOptions]] = DispersiveAnalyzeOptions

    # inner freqs stores MHz on disk (disk Hz) -> scale=1e6; outer ge index -> IDENTITY
    RUN_SPEC: ClassVar[RunSpec[DispersiveResult, DispersiveCfg]] = RunSpec(
        tag="twotone/ge/dispersive",
        result_type=DispersiveResult,
        cfg_type=DispersiveCfg,
        cfg_schema_version="3.0",
        labber_variables=("data",),
        native_v3=AxesSpec(
            axes=(
                AxesSpec.Axis("freqs", label="Frequency", unit="Hz", scale=1e6),
                AxesSpec.Axis(
                    values=_PREPARATION_STATES,
                    label="Amplitude",
                    unit="None",
                    dtype=np.int64,
                ),
            ),
            z=AxesSpec.Z("signals", label="Signal", unit="a.u."),
            result_type=DispersiveResult,
            cfg_type=DispersiveCfg,
            cfg_schema_version="3.0",
            tag="twotone/ge/dispersive",
        ),
    )

    def run(
        self,
        cfg: DispersiveCfg,
        *,
        context: RunContext,
    ) -> DispersiveResult:
        """Compare resonator spectra without and with a qubit preparation pulse.

        Reset and apply the optional init pulse, then omit or apply the
        configured qubit pulse (nominally pi) before frequency-swept readout.
        Return mean complex IQ for both branches; analysis infers the
        dispersive shift from their resonance separation.
        """
        # 1. Prepare a common frequency axis and separate IQ traces for both branches.
        cfg = deepcopy(cfg)
        soc, soccfg = context.soc, context.soccfg

        freq_sweep = cfg.freq

        freqs = sweep2array(
            freq_sweep,
            "freq",
            {
                "soccfg": soccfg,
                "gen_ch": cfg.readout.gen_ch,
                "ro_ch": cfg.readout.ro_ch,
            },
        )

        # 2. Monitor the readout resonance contrast of both preparations.
        fig, ax = context.plots.subplots(num="measurement", layout="constrained")
        title = "Dispersive shift"
        ax.set(
            xlabel="Readout RF frequency (MHz)",
            ylabel="Mean IQ magnitude (a.u.)",
            title=title,
        )
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        viewer = live_line(ax, num_lines=2)
        for line, color, label in zip(
            ax.lines, ("C0", "C3"), ("No π pulse", "With π pulse"), strict=True
        ):
            line.set(color=color, marker="o", markersize=3, label=label)
        ax.legend(loc="lower right", ncols=2)

        @context.plots.on_plot_thread
        def update(data: NDArray[np.complex128]) -> tuple[Artist, ...]:
            """Refresh the absolute IQ amplitude curves for both preparations.

            data is complex IQ shaped (preparation, readout frequency).
            Return the changed artists without modifying the input array.
            """
            # Display absolute IQ amplitude for both preparations.
            return viewer.set(freqs, np.abs(data))

        fig.show()
        signals_buffer = SignalBuffer(
            (2, len(freqs)),
            on_update=update,
        )

        # 3. Sweep readout frequency for both preparations in the same FPGA program.
        with Schedule(signals_buffer, scope=context.scope) as sched:
            builder = TimelineBuilder(
                soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay
            )
            builder.add_loop("ge", 2)
            freq_param = builder.add_sweep("freq", cfg.freq)

            if cfg.reset is not None:
                builder.emit(cfg.reset.build("reset"))
            builder.emit(Pulse("init_pulse", cfg.init_pulse))
            with builder.branch(by="ge", align_timeline=False) as cases, cases.case(1):
                builder.emit(Pulse("qub_pulse", cfg.qub_pulse))
            builder.emit(PulseReadout("readout", cfg.readout, freq=freq_param))
            prog = builder.build()
            run_acquire(sched, prog, soc, rounds=cfg.rounds)

        return DispersiveResult(freqs=freqs, signals=signals_buffer.array)

    def analyze(
        self,
        source: RunRecord[DispersiveCfg, DispersiveResult],
        options: DispersiveAnalyzeOptions,
        *,
        plots: Plots,
    ) -> DispersiveAnalysis:
        """Fit the two resonator IQ traces with a shared electrical delay.

        Return half the absolute resonance separation (chi) and the average
        FWHM in MHz. ``fit_bg_amp_slope`` allows a sloped amplitude background;
        the ``fit`` figure shows spectra and normalized IQ circles. The
        source cfg may be None; the preparation labels alone do not establish
        state purity or a readout fidelity.
        """
        # 1. Estimate a common electrical delay for the two state-dependent resonances.
        result = source.result

        freqs = result.freqs
        signals = result.signals
        g_signals, e_signals = signals[0, :], signals[1, :]
        g_amps, e_amps = np.abs(g_signals), np.abs(e_signals)

        branch_seed = find_edelay_branch(freqs, np.stack((g_signals, e_signals)))
        g_edelay = fit_edelay(freqs, g_signals, branch_seed=branch_seed)
        e_edelay = fit_edelay(freqs, e_signals, branch_seed=branch_seed)
        edelay = 0.5 * (g_edelay + e_edelay)

        model = get_proper_model(freqs, g_signals)
        # 2. Fit both complex resonances with the selected hanger or transmission model.
        dense = np.linspace(float(freqs.min()), float(freqs.max()), 240)
        if isinstance(model, HangerModel):
            g_params = model.fit(
                freqs,
                g_signals,
                edelay=edelay,
                fit_bg_amp_slope=options.fit_bg_amp_slope,
            )
            e_params = model.fit(
                freqs,
                e_signals,
                edelay=edelay,
                fit_bg_amp_slope=options.fit_bg_amp_slope,
            )
            g_fit = np.abs(model.calc_signals(dense, **g_params))
            e_fit = np.abs(model.calc_signals(dense, **e_params))
        else:
            g_params = model.fit(
                freqs,
                g_signals,
                edelay=edelay,
                fit_bg_amp_slope=options.fit_bg_amp_slope,
            )
            e_params = model.fit(
                freqs,
                e_signals,
                edelay=edelay,
                fit_bg_amp_slope=options.fit_bg_amp_slope,
            )
            g_fit = np.abs(model.calc_signals(dense, **g_params))
            e_fit = np.abs(model.calc_signals(dense, **e_params))

        g_freq, g_fwhm = g_params["freq"], g_params["fwhm"]
        e_freq, e_fwhm = e_params["freq"], e_params["fwhm"]

        # 3. Infer the dispersive splitting and mean linewidth from both resonances.
        chi = abs(g_freq - e_freq) / 2  # dispersive shift χ/2π
        avg_fwhm = (g_fwhm + e_fwhm) / 2  # average linewidth κ/2π

        fig, ax = plots.subplots(num="fit", figsize=(8, 5.3), layout="constrained")
        fig.suptitle(
            "Dispersive shift\n"
            f"Half splitting χ/2π = {chi:.4g} MHz · Mean FWHM κ/2π = {avg_fwhm:.4g} MHz"
        )
        ax.scatter(
            freqs, g_amps, marker="o", s=9, color="C0", label="No π pulse · measured"
        )
        ax.scatter(
            freqs, e_amps, marker="o", s=9, color="C3", label="With π pulse · measured"
        )
        ax.plot(dense, g_fit, color="C0", label="No π pulse · fit")
        ax.plot(dense, e_fit, color="C3", label="With π pulse · fit")
        ax.axvline(g_freq, color="C0", linestyle=":", alpha=0.7)
        ax.axvline(e_freq, color="C3", linestyle=":", alpha=0.7)
        ax.set(
            xlabel="Readout RF frequency (MHz)",
            ylabel="Mean IQ magnitude (a.u.)",
            title=f"No π: {g_freq:.6g} MHz (FWHM {g_fwhm:.4g} MHz)\n"
            f"With π: {e_freq:.6g} MHz (FWHM {e_fwhm:.4g} MHz)",
        )
        ax.legend(loc="lower right", ncols=2)

        circles, _ = plots.subplots(
            num="iq-circles", ncols=2, figsize=(8, 4.8), layout="constrained"
        )
        circles.suptitle("Dispersive shift · IQ fit diagnostics")
        ax_g, ax_e = circles.axes
        _plot_circle_fit(ax_g, freqs, g_signals, dict(g_params), "C0", "No π pulse")
        _plot_circle_fit(ax_e, freqs, e_signals, dict(e_params), "C3", "With π pulse")

        return DispersiveAnalysis(chi, avg_fwhm)
