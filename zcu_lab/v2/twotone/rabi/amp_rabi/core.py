from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated, ClassVar, Self

import numpy as np
from matplotlib.artist import Artist
from matplotlib.ticker import MaxNLocator
from numpy.typing import NDArray
from pydantic import Field
from pydantic.dataclasses import dataclass as validated_dataclass
from zcu_tools.analysis.fitting import FitQuality, cosfunc, fit_rabi
from zcu_tools.analysis.shot_uncertainty import iq_shot_sem
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.datafile import Axis, DataArray, Variable
from zcu_tools.experiment import BaseResult, DataMeta, Experiment, RunSpec, config
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.stats_data import decode_product_sums, encode_product_sums
from zcu_tools.experiment.v2.runtime import RunOptions, run_acquire_reduced
from zcu_tools.experiment.v2.runtime.schedule import Schedule, SignalBuffer
from zcu_tools.experiment.v2.utils.round_zcu import sweep2array
from zcu_tools.experiment.v2.utils.snr import snr_checker
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import Pulse, Readout, Reset, SweepCfg, TimelineBuilder
from zcu_tools.program.v2.read_axes import IQ, IQStats, ProductSums, product_sums
from zcu_tools.utils.process import find_rotate_angle

from zcu_lab.v2.support import live_errorbar

_PULSE_GAIN_LABEL = "Pulse gain (a.u.)"
_IQ_PROJECTION_LABEL = "IQ projection (a.u.)"


class AmpRabiStats(ProductSums):
    """Second-order, offset-corrected statistics of one integrated readout."""

    iq = IQ("readout")


_IQ_SUMS_META = DataMeta("IQ sums", dims=("Gain",))


@dataclass(frozen=True)
class AmpRabiResult(BaseResult):
    """Drive gains (DAC full-scale fractions) and retained-shot IQ sums.

    amps has shape (Ngain,); sums has shape (Ngain, 6) in the offset-corrected
    IQ frame, with all-NaN rows for unmeasured gains. Read the mean and moments
    from stats.iq; there is no separately stored mean.
    """

    amps: Annotated[NDArray[np.float64], DataMeta("Gain")]
    sums: NDArray[np.float64]

    @property
    def stats(self) -> AmpRabiStats:
        """Interpret the original sums without copying or trimming gains."""
        return AmpRabiStats(self.sums)

    def save(self) -> dict[str, DataArray]:
        """Encode the gain coordinate, IQ sums and ordered moment labels."""
        return {**super().save(), **encode_product_sums(self.stats, _IQ_SUMS_META)}

    @classmethod
    def load(cls, data: Mapping[str, DataArray], /, **custom_fields: object) -> Self:
        """Restore gains and sums, rejecting incompatible dimensions or labels."""
        stats = decode_product_sums(data, AmpRabiStats, _IQ_SUMS_META)
        return super().load(data, sums=stats.sums, **custom_fields)


@validated_dataclass(frozen=True)
class AmpRabiAnalyzeOptions:
    skip: Annotated[
        int,
        FieldMeta(
            label="Skip points",
            unit="count",
            description="Leave this many leading points out of the fit.",
        ),
        Field(ge=0),
    ] = 0


@dataclass(frozen=True)
class AmpRabiAnalysis:
    pi_amp: float
    pi_amp_err: float
    pi2_amp: float
    pi2_amp_err: float
    fit_quality: Mapping[str, FitQuality] | None = None


def _rabi_rotation(signals: NDArray[np.complex128]) -> complex | None:
    """Return the rotation aligning mean complex IQ with the real axis, or None."""
    try:
        angle = find_rotate_angle(signals)
    except ValueError:
        return None
    return complex(np.exp(-1j * angle))


def _project_real(
    signals: NDArray[np.complex128], rotation: complex | None
) -> NDArray[np.float64]:
    """Return the real component after rotation, or the original I if absent."""
    return signals.real if rotation is None else (signals * rotation).real


def rabi_signal2real(signals: NDArray[np.complex128]) -> NDArray[np.float64]:
    """Project mean complex IQ onto its principal axis, or take I if undefined."""
    return _project_real(signals, _rabi_rotation(signals))


def rabi_contrast_with_sem(
    iq: IQStats,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return projected mean IQ and shot SEM along the same direction.

    The input is a one-dimensional gain trace of second-order IQ statistics.
    Use I when rotation is undefined. Points with fewer than two shots or
    missing sums have NaN SEM. Invalid moments raise ValueError.
    """
    mean = iq.mean
    rotation = _rabi_rotation(mean)
    direction = (1.0, 0.0) if rotation is None else (rotation.real, -rotation.imag)
    return _project_real(mean, rotation), iq_shot_sem(iq.sums, direction=direction)


class AmpRabiCfg(ConfigBase):
    reset: Annotated[Reset.Cfg | None, FieldMeta(label="Reset")] = None
    init_pulse: Annotated[
        Pulse.Cfg | None,
        FieldMeta(
            label="Init Pulse",
            description="Fixed preparation pulse before each gain-swept Rabi pulse; None skips preparation.",
        ),
    ] = None
    qub_pulse: Annotated[Pulse.Cfg, FieldMeta(label="Rabi Pulse")]
    readout: Annotated[Readout.Cfg, FieldMeta(label="Readout")]
    gain: Annotated[
        SweepCfg,
        FieldMeta(
            label="Pulse gain",
            unit="a.u.",
            description="Sweep the drive gain at fixed pulse length and carrier; 1 is full scale.",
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
    earlystop_snr: Annotated[
        float | None,
        FieldMeta(
            label="Early-stop SNR",
            description="Stop after a completed round reaches this SNR; None disables.",
        ),
    ] = Field(default=None, gt=0)
    relax_delay: Annotated[
        float,
        FieldMeta(
            label="Relax delay",
            unit="µs",
            decimals=3,
            description="Relaxation delay after each repetition.",
        ),
    ]


def _labber_curve(result: AmpRabiResult) -> Mapping[str, Variable]:
    """Export a single complex mean IQ trace on the original gain coordinate."""
    gain = Axis("Gain", "", result.amps)
    return {"data": Variable(values=result.stats.iq.mean, axes=(gain,), unit="a.u.")}


class AmpRabiExp(Experiment[AmpRabiResult, AmpRabiCfg]):
    Options: ClassVar[type[AmpRabiAnalyzeOptions]] = AmpRabiAnalyzeOptions

    RUN_SPEC: ClassVar[RunSpec[AmpRabiResult, AmpRabiCfg]] = RunSpec(
        tag="twotone/ge/rabi_gain",
        result_type=AmpRabiResult,
        cfg_type=AmpRabiCfg,
        cfg_schema_version="3.0",
        labber_builder=_labber_curve,
    )

    def run(
        self,
        cfg: AmpRabiCfg,
        *,
        context: RunContext,
    ) -> AmpRabiResult:
        """Apply the configured reset and init pulse, sweep qubit drive gain at fixed duration, and read out.

        The configured readout must supply one integrated ADC read per shot without masking.
        Show projected IQ and shot SEM and, if configured, check early-stop SNR after completed rounds.
        Return quantized gains and offset-corrected IQ sums of retained shots.
        """
        # 1. Quantize drive gains for rotation-amplitude calibration.
        cfg = deepcopy(cfg)
        soc, soccfg = context.soc, context.soccfg

        gains = sweep2array(
            cfg.gain,
            "gain",
            {"soccfg": soccfg, "gen_ch": cfg.qub_pulse.ch},
        )

        # 2. Monitor Rabi contrast as the rotation amplitude changes.
        fig, ax = context.plots.subplots(num="measurement")
        ax.set(
            title="Amplitude Rabi",
            xlabel=_PULSE_GAIN_LABEL,
            ylabel=_IQ_PROJECTION_LABEL,
        )
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        viewer = live_errorbar(ax)

        @context.plots.on_plot_thread
        def update(sums: NDArray[np.float64]) -> tuple[Artist, ...]:
            """Update the live trace and shot SEM; return changed artists."""
            contrast, sem = rabi_contrast_with_sem(AmpRabiStats(sums).iq)
            return viewer.set(gains, contrast, sem)

        fig.show()

        # 3. Keep pulse duration fixed while the FPGA sweeps its rotation amplitude.
        builder = TimelineBuilder(soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay)
        gain_param = builder.add_sweep("gain", cfg.gain)
        if cfg.reset is not None:
            builder.emit(cfg.reset.build("reset"))
        builder.emit(Pulse("init_pulse", cfg.init_pulse))
        builder.emit(Pulse("qub_pulse", cfg.qub_pulse, gain=gain_param))
        builder.emit(Readout("readout", cfg.readout))
        prog = builder.build()
        reducer = product_sums(prog, AmpRabiStats.axes)
        buffer = SignalBuffer(
            (len(gains), *reducer.feature_shape), dtype=np.float64, on_update=update
        )
        with Schedule(buffer, scope=context.scope) as sched:
            run_acquire_reduced(
                sched,
                prog,
                soc,
                reducer=reducer,
                rounds=cfg.rounds,
                options=RunOptions(
                    stop_condition=snr_checker(
                        buffer.at(),
                        cfg.earlystop_snr,
                        lambda sums: rabi_signal2real(AmpRabiStats(sums).iq.mean),
                    ),
                ),
            )

        return AmpRabiResult(amps=gains, sums=buffer.array)

    def analyze(
        self,
        source: RunRecord[AmpRabiCfg, AmpRabiResult],
        options: AmpRabiAnalyzeOptions,
        *,
        plots: Plots,
    ) -> AmpRabiAnalysis:
        """Fit a nondecaying Rabi oscillation and return pi/pi2 gains and errors.

        Skip the first ``options.skip`` points and project IQ onto a real
        contrast axis. The point nearest zero gain fixes the phase to 0 or
        180 degrees. Plot the shot SEM along the same axis; invalid statistics
        raise ValueError. Skipping points does not trim the source record.
        Publish ``fit`` and report fit quality; these are pulse amplitude
        calibrations, not gate fidelities. Source cfg may be None.
        """
        # 1. Calibrate pi and pi/2 gains from unskipped contrast using the near-zero-gain phase.
        result = source.result

        kept = slice(options.skip, None)
        gains = result.amps[kept]
        real_signals, sem = rabi_contrast_with_sem(AmpRabiStats(result.sums[kept]).iq)

        zero_signal = real_signals[np.argmin(np.abs(gains))]
        if zero_signal > 0.5 * (np.max(real_signals) + np.min(real_signals)):
            init_phase = 0.0
        else:
            init_phase = 180.0

        fit = fit_rabi(gains, real_signals, decay=False, init_phase=init_phase)
        pi_amp, pi_amp_err = fit.pi_x, fit.pi_x_err
        pi2_amp, pi2_amp_err = fit.pi2_x, fit.pi2_x_err

        # 2. Assess the oscillation fit and uncertainty of the calibrated rotation gains.
        fig, ax = plots.subplots(
            num="fit", figsize=config.figsize, layout="constrained"
        )

        ax.errorbar(
            gains,
            real_signals,
            yerr=sem,
            label="Measured ± shot SEM",
            fmt=".",
            markersize=5,
        )
        fit_gains = np.linspace(gains.min(), gains.max(), 200)
        r2 = fit.quality.r2
        fit_label = "Fit (R² unavailable)" if r2 is None else f"Fit (R² = {r2:.3f})"
        ax.plot(fit_gains, cosfunc(fit_gains, *fit.params), "-", label=fit_label)
        ax.axvline(
            pi_amp, ls="--", c="red", label=f"π = {pi_amp:.3g} ± {pi_amp_err:.2g} a.u."
        )
        ax.axvspan(pi_amp - pi_amp_err, pi_amp + pi_amp_err, color="red", alpha=0.2)
        ax.axvline(
            pi2_amp,
            ls="--",
            c="red",
            label=f"π/2 = {pi2_amp:.3g} ± {pi2_amp_err:.2g} a.u.",
        )
        ax.axvspan(pi2_amp - pi2_amp_err, pi2_amp + pi2_amp_err, color="red", alpha=0.2)
        ax.set(
            xlabel=_PULSE_GAIN_LABEL,
            ylabel=_IQ_PROJECTION_LABEL,
        )
        fig.suptitle("Amplitude Rabi")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=2)

        # Include the gain uncertainties in the GUI summary as well as the figure.
        return AmpRabiAnalysis(
            pi_amp, pi_amp_err, pi2_amp, pi2_amp_err, fit_quality={"fit": fit.quality}
        )
