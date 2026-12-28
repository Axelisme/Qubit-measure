"""T1 relaxation with a fixed-gain background tone."""

from __future__ import annotations

from copy import deepcopy
from typing import Annotated, ClassVar

import numpy as np
import zcu_tools.analysis.fitting as ft
from matplotlib.ticker import MaxNLocator
from numpy.typing import NDArray
from pydantic.dataclasses import dataclass
from zcu_tools.analysis.fitting import (
    fit_decay,
    fit_dual_decay,
)
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.experiment import AxesSpec, Experiment, RunSpec, config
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

from zcu_lab.v2.support import live_line
from zcu_lab.v2.twotone.time_domain.trace import trace_labber

from .core import T1Analysis, T1Result, t1_signal2real


@dataclass(frozen=True)
class T1WithToneAnalyzeOptions:
    """Select a single decay or a sum of two decays for the measured IQ."""

    dual_exp: bool = False


class T1WithToneCfg(ConfigBase):
    reset: Reset.Cfg | None = None
    pi_pulse: Pulse.Cfg
    test_pulse: Pulse.Cfg
    readout: Readout.Cfg
    length: Annotated[SweepCfg, FieldMeta(label="Length", unit="µs")]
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


class T1WithToneExp(Experiment[T1Result, T1WithToneCfg]):
    Options: ClassVar[type[T1WithToneAnalyzeOptions]] = T1WithToneAnalyzeOptions

    RUN_SPEC: ClassVar[RunSpec[T1Result, T1WithToneCfg]] = RunSpec(
        result_type=T1Result,
        cfg_type=T1WithToneCfg,
        cfg_schema_version="3.0",
        tag="twotone/ge/t1_with_tone",
        labber_builder=trace_labber,
        native_v3=AxesSpec(
            axes=(AxesSpec.Axis("times", label="Time", unit="s", scale=1e-6),),
            z=AxesSpec.Z("average", label="Signal", unit="a.u."),
            result_type=T1Result,
            cfg_type=T1WithToneCfg,
            cfg_schema_version="3.0",
            tag="twotone/ge/t1_with_tone",
        ),
    )

    def run(self, cfg: T1WithToneCfg, *, context: RunContext) -> T1Result:
        """Measure relaxation while applying a test tone after the π pulse.

        cfg supplies reset, π, test tone and readout modules plus a tone-length
        sweep in us. context supplies acquisition and live plots. Sweep the
        tone duration on its generator grid, then read out; return quantized
        durations and mean complex IQ with shape (time,), keeping NaN for
        unmeasured points. Invalid pulse or sweep settings propagate validation
        or compilation errors.
        """
        # 1. Prepare tone durations on the test generator's grid.
        cfg = deepcopy(cfg)
        soc, soccfg = context.soc, context.soccfg

        lengths = sweep2array(
            cfg.length,
            "time",
            {"soccfg": soccfg, "gen_ch": cfg.test_pulse.ch},
        )

        # 2. Show the mean relaxation contrast during acquisition.
        fig, ax = context.plots.subplots(num="measurement")
        ax.set(xlabel="Time (µs)", ylabel="Amplitude (a.u.)")
        ax.set_title("T1 with tone")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid()
        viewer = live_line(ax)

        @context.plots.on_plot_thread
        def update(data: NDArray[np.complex128]):
            """Update the time trace from mean IQ and return changed artists."""
            return viewer.set(lengths, t1_signal2real(data))

        fig.show()
        signals_buffer = SignalBuffer(
            (len(lengths),),
            on_update=update,
        )
        with Schedule(signals_buffer, scope=context.scope) as sched:
            # 3. Sweep the tone after excitation, then acquire the readout IQ.
            builder = TimelineBuilder(
                soccfg, reps=cfg.reps, relax_delay=cfg.relax_delay
            )
            length_sweep = cfg.length
            length_param = builder.add_sweep("length", length_sweep)

            if cfg.reset is not None:
                builder.emit(cfg.reset.build("reset"))
            builder.emit(Pulse(name="pi_pulse", cfg=cfg.pi_pulse))
            builder.emit(Pulse("test_pulse", cfg.test_pulse, length=length_param))
            builder.emit(Readout("readout", cfg.readout))
            prog = builder.build()
            run_acquire(sched, prog, soc, rounds=cfg.rounds)

        # 4. Return acquired averages without filling unfinished points.
        return T1Result(times=lengths, average=signals_buffer.array)

    def analyze(
        self,
        source: RunRecord[T1WithToneCfg, T1Result],
        options: T1WithToneAnalyzeOptions,
        *,
        plots: Plots,
    ) -> T1Analysis:
        """Fit relaxation IQ and publish the measured and fitted time traces.

        Pass saved times in us and complex IQ plus the single/dual-decay option.
        Return T1Analysis lifetimes and errors in us; cfg is not needed. Fitting
        failures propagate. Publish the fit figure without changing the record.
        """
        # 1. Project the saved IQ onto its real response axis.
        result = source.result
        dual_exp = options.dual_exp

        xs, signals = result.times, result.signals

        real_signals = t1_signal2real(signals)

        # 2. Fit the selected single- or dual-decay model.
        if dual_exp:
            fit = fit_dual_decay(xs, real_signals)
            t1b, t1berr, t1, t1err, y_fit, pOpt = (
                fit.decay_time1,
                fit.decay_time1_err,
                fit.decay_time2,
                fit.decay_time2_err,
                fit.curve,
                fit.params,
            )
        else:
            fit = fit_decay(xs, real_signals)
            t1, t1err, y_fit, pOpt = (
                fit.decay_time,
                fit.decay_time_err,
                fit.curve,
                fit.params,
            )
            t1b = 0.0
            t1berr = 0.0

        t1_str = f"{t1:.2f}µs ± {t1err:.2f}µs"
        t1b_str = f"{t1b:.2f}µs ± {t1berr:.2f}µs" if dual_exp else "N/A"

        # 3. Compare the measured decay and fitted components.
        fig, ax = plots.subplots(num="fit", figsize=config.figsize)

        ax.plot(xs, real_signals, label="meas", ls="none", marker="o", markersize=3)
        ax.plot(xs, y_fit, label="fit")
        if dual_exp:
            ax.plot(xs, ft.expfunc(xs, *pOpt[:3]), linestyle="--", label="t1b fit")
            ax.set_title(f"T1 with tone · T1 = {t1_str}, T1b = {t1b_str}", fontsize=15)
        else:
            ax.set_title(f"T1 with tone · T1 = {t1_str}", fontsize=15)
        ax.set_xlabel("Time (µs)")
        ax.set_ylabel("Signal Real (a.u.)")
        ax.legend(loc="upper right")
        ax.grid(True)

        fig.tight_layout()

        # 4. Return lifetimes without treating projected IQ as population.
        return T1Analysis(
            t1=float(t1),
            t1_err=float(t1err),
            t1b=float(t1b) if dual_exp else None,
            t1b_err=float(t1berr) if dual_exp else None,
        )
