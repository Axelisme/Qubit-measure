from __future__ import annotations

from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated, ClassVar, Literal

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from numpy.typing import NDArray
from pydantic import Field
from zcu_tools.cfg_model import ConfigBase, DeviceName, FieldMeta
from zcu_tools.experiment import (
    BaseResult,
    DataMeta,
    Experiment,
    GroupedAxesSpec,
    GroupedLoadData,
    RunSpec,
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
from zcu_tools.experiment.v2.utils.snr import snr_as_signal
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import (
    IQ,
    Pulse,
    Readout,
    Reset,
    SweepCfg,
    TimelineBuilder,
)
from zcu_tools.program.v2.read_axes import product_sums

from zcu_lab.v2.jpa.auto_optimize.optimizer import JPAOptimizer
from zcu_lab.v2.support import live_line, live_scatter
from zcu_lab.v2.support.device import set_flux, set_rf_frequency, set_rf_power


@dataclass(frozen=True)
class JPAOptimizeResult(BaseResult):
    """Sampled device bias, pump MHz/dBm, optimizer phase indices, and GE SNR.

    All arrays follow iteration order; unmeasured settings and scores remain
    NaN. Phase labels record the search stage, not a physical pulse phase.
    """

    iterations: Annotated[NDArray[np.int64], DataMeta("Iteration", unit="a.u.")]
    fluxes: Annotated[
        NDArray[np.float64], DataMeta("jpa_flux", dims=("Iteration",), unit="a.u.")
    ]
    freqs: Annotated[
        NDArray[np.float64], DataMeta("jpa_freq", dims=("Iteration",), unit="MHz")
    ]
    powers: Annotated[
        NDArray[np.float64], DataMeta("jpa_power", dims=("Iteration",), unit="dBm")
    ]
    phases: Annotated[
        NDArray[np.int32], DataMeta("jpa_phase", dims=("Iteration",), unit="index")
    ]
    signals: Annotated[
        NDArray[np.float64], DataMeta("snr", dims=("Iteration",), unit="a.u.")
    ]

    @property
    def params(self) -> NDArray[np.float64]:
        """Return candidate rows in [bias device value, pump MHz, pump dBm] order."""
        return np.column_stack((self.fluxes, self.freqs, self.powers))


@dataclass(frozen=True)
class JPAOptimizeAnalysis:
    best_flux: float
    best_freq: float
    best_power: float


def _build_jpa_auto_result(data: GroupedLoadData[JPAOptCfg]) -> JPAOptimizeResult:
    """Restore an iteration-aligned result from historical grouped arrays."""
    scores = data.variable("snr")
    result = JPAOptimizeResult(
        iterations=scores.axes[0],
        fluxes=data.variable("jpa_flux").z,
        freqs=data.variable("jpa_freq").z,
        powers=data.variable("jpa_power").z,
        phases=data.variable("jpa_phase").z,
        signals=scores.z,
    )
    if any(
        column.shape != result.iterations.shape
        for column in (result.fluxes, result.freqs, result.powers, result.phases)
    ):
        raise ValueError("JPA auto-optimize variables must share the iteration length")
    return result


class JPAOptCfg(ConfigBase):
    reset: Annotated[
        Reset.Cfg | None,
        FieldMeta(
            label="Reset",
            description="Select a qubit reset before readout; leave empty to skip it.",
        ),
    ] = None
    pi_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit π pulse",
            description="Select the calibrated g→e pulse for the excited preparation only.",
        ),
    ]
    readout: Annotated[
        Readout.Cfg,
        FieldMeta(
            label="Readout",
            description="Select the calibrated resonator pulse and IQ integration for both preparations.",
        ),
    ]
    jpa_flux_dev: Annotated[
        DeviceName,
        FieldMeta(
            label="JPA flux-bias source",
            description="Select the DC source that sets the JPA bias.",
        ),
    ]
    jpa_rf_dev: Annotated[
        DeviceName,
        FieldMeta(
            label="JPA pump RF source",
            description="Select the RF source whose JPA pump frequency and power are varied.",
        ),
    ] = ""
    flux_unit: Annotated[
        Literal["A", "V", "native"],
        FieldMeta(
            label="JPA bias unit",
            description="Match the source unit: amps, volts, or its native coordinate; the sweep values are not converted.",
        ),
    ]
    jpa_flux: Annotated[
        SweepCfg,
        FieldMeta(
            label="JPA flux-bias value",
            description="Enter bias search bounds in JPA bias unit and a relative sampling resolution.",
        ),
    ]
    jpa_freq: Annotated[
        SweepCfg,
        FieldMeta(
            label="JPA pump RF frequency",
            unit="MHz",
            description="Enter the absolute pump RF search bounds (MHz) and relative sampling resolution.",
        ),
    ]
    jpa_power: Annotated[
        SweepCfg,
        FieldMeta(
            label="JPA pump source power",
            unit="dBm",
            description="Enter the pump source power bounds (dBm) and relative sampling resolution.",
        ),
    ]
    num_points: Annotated[
        int,
        FieldMeta(
            label="Candidate budget",
            unit="count",
            description="Enter the total number of JPA settings to measure (at least four).",
        ),
    ] = Field(ge=4, strict=True)
    skew_penalty: Annotated[
        float,
        FieldMeta(
            label="IQ shape penalty",
            unit="a.u.",
            decimals=3,
            description="Enter a nonnegative weight for unequal IQ widths and skew; 0 uses separation SNR alone.",
        ),
    ] = Field(default=0.0, ge=0.0)
    seed: Annotated[
        int | None,
        FieldMeta(
            label="Optimizer seed",
            description=(
                "Enter a nonnegative integer to repeat candidate choices for the same score history; "
                "leave blank for a new search."
            ),
        ),
    ] = None
    reps: Annotated[
        int,
        FieldMeta(
            label="Reps",
            unit="count",
            description="Enter the shots per preparation at each setting in one round.",
        ),
    ]
    rounds: Annotated[
        int,
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Enter the number of acquisition rounds per setting.",
        ),
    ] = 1
    relax_delay: Annotated[
        float,
        FieldMeta(
            label="Relaxation wait",
            unit="µs",
            decimals=3,
            description="Enter the wait after readout for relaxation before the next shot (µs).",
        ),
    ]


_JPA_AUTO_ITERATION_AXIS = (
    VariableAxisSpec.generated_arange(label="Iteration", unit="a.u.", dtype=np.int64),
)
_NATIVE_V3 = GroupedAxesSpec(
    variables=(
        VariableSpec(
            variable="jpa_flux",
            axes=_JPA_AUTO_ITERATION_AXIS,
            z=VariableZSpec(
                field_name="fluxes",
                label="JPA Flux",
                # Canonical flux unit is the neutral device-native value: the
                # generic set_flux knob carries no physical-unit guarantee, so
                # a.u. is the only honest cross-device contract (identity
                # scale; legacy 'A' grouped files migrate, never load).
                unit="a.u.",
                dtype=np.float64,
            ),
        ),
        VariableSpec(
            variable="jpa_freq",
            axes=_JPA_AUTO_ITERATION_AXIS,
            z=VariableZSpec(
                field_name="freqs",
                label="JPA Frequency",
                unit="Hz",
                scale=1e6,
                dtype=np.float64,
            ),
        ),
        VariableSpec(
            variable="jpa_power",
            axes=_JPA_AUTO_ITERATION_AXIS,
            z=VariableZSpec(
                field_name="powers",
                label="JPA Power",
                unit="dBm",
                dtype=np.float64,
            ),
        ),
        VariableSpec(
            variable="jpa_phase",
            axes=_JPA_AUTO_ITERATION_AXIS,
            z=VariableZSpec(
                field_name="phases",
                label="JPA Phase",
                unit="index",
                dtype=np.int32,
            ),
        ),
        VariableSpec(
            variable="snr",
            axes=_JPA_AUTO_ITERATION_AXIS,
            z=VariableZSpec(
                field_name="signals",
                label="SNR",
                unit="a.u.",
                dtype=np.float64,
            ),
        ),
    ),
    result_type=JPAOptimizeResult,
    cfg_type=JPAOptCfg,
    tag="jpa/auto_optimize",
    cfg_schema_version="3.0",
    result_builder=_build_jpa_auto_result,
)


class AutoOptimizeExp(Experiment[JPAOptimizeResult, JPAOptCfg]):
    RUN_SPEC: ClassVar[RunSpec[JPAOptimizeResult, JPAOptCfg]] = RunSpec(
        tag=_NATIVE_V3.tag,
        result_type=JPAOptimizeResult,
        cfg_type=JPAOptCfg,
        cfg_schema_version=_NATIVE_V3.cfg_schema_version,
        labber_variables=("jpa_flux", "jpa_freq", "jpa_power", "jpa_phase", "snr"),
        native_v3=_NATIVE_V3,
    )

    def run(self, cfg: JPAOptCfg, *, context: RunContext) -> JPAOptimizeResult:
        """Search JPA flux, pump frequency, and pump power for high readout SNR.

        For each candidate, set flux/frequency/power, reset, select no pulse
        or a pi pulse, and read out both preparation branches. Their IQ
        moments give SNR with the configured skew penalty, not assignment
        fidelity. Feed the previous SNR to the optimizer for the next point.
        Return sampled [flux device value, MHz, dBm], search phases, and SNR.

        Sweep bounds and relative resolution hints guide the search; they
        do not define a Cartesian scan. ``num_points`` is an integer budget
        of at least four evaluations. Both device names must exist in
        ``context.devices``; ``flux_unit`` is used without conversion.
        Optimizer exhaustion before the budget is consumed is an error.
        """
        # 1. Allocate the search budget and iteration-aligned result arrays.
        cfg = deepcopy(cfg)
        soc, soccfg = context.soc, context.soccfg
        num_points = cfg.num_points
        flux_sweep = cfg.jpa_flux
        freq_sweep = cfg.jpa_freq
        gain_sweep = cfg.jpa_power

        optimizer = JPAOptimizer(
            flux_sweep, freq_sweep, gain_sweep, num_points, cfg.seed
        )
        iterations = np.arange(num_points, dtype=np.int64)
        fluxes, freqs, powers = np.full((3, num_points), np.nan, dtype=np.float64)
        phases = np.zeros(num_points, dtype=np.int32)
        unit = "a.u." if cfg.flux_unit == "native" else cfg.flux_unit
        update = self._show_search_plot(context, unit)

        def plot_fn(data: NDArray[np.float64]) -> None:
            """Update the live JPA artists from the latest acquired signals."""
            update(JPAOptimizeResult(iterations, fluxes, freqs, powers, phases, data))

        signals_buffer = SignalBuffer(
            (num_points,), dtype=np.float64, on_update=plot_fn
        )

        def score(sums: NDArray[np.float64]) -> NDArray[np.float64]:
            """Return the g/e separation score for one pump and bias setting.

            Convert the two states' readout IQ sums through order three using
            the configured skew penalty. Return a scalar float64 array, NaN
            if either state has no shots.
            """
            return snr_as_signal(sums, skew_penalty=cfg.skew_penalty)

        # 2. Use the previous SNR to choose and apply the next pump/bias setting.
        with Schedule(signals_buffer, scope=context.scope) as sched:
            for idx, step in sched.scan("Iteration", range(num_points)):
                last_snr = None
                if idx > 0:
                    last_snr = np.abs(signals_buffer.array[idx - 1])
                cur_params = optimizer.next_params(idx, last_snr)
                if cur_params is None:
                    raise RuntimeError(
                        "JPA optimizer exhausted before consuming its budget: "
                        f"iteration={idx}, num_points={num_points}, "
                        f"phase={optimizer.phase}"
                    )

                fluxes[idx], freqs[idx], powers[idx] = cur_params
                phases[idx] = optimizer.phase
                set_flux(
                    context.devices[cfg.jpa_flux_dev],
                    fluxes[idx],
                    unit=cfg.flux_unit,
                    stop=context.scope.stop,
                    progress=False,
                )
                set_rf_frequency(context.devices[cfg.jpa_rf_dev], 1e6 * freqs[idx])
                set_rf_power(context.devices[cfg.jpa_rf_dev], powers[idx])

                # 3. Compare reset-only and pi-prepared readout for this candidate.
                builder = TimelineBuilder(
                    soccfg,
                    reps=cfg.reps,
                    relax_delay=cfg.relax_delay,
                )
                builder.add_loop("ge", 2)
                if cfg.reset is not None:
                    builder.emit(Reset("reset", cfg.reset))
                builder.delay_by_timeline()
                # Empty g case has no pi-length padding; preserve each case's readout time.
                with (
                    builder.branch(by="ge", align_timeline=False) as cases,
                    cases.case(1),
                ):
                    builder.emit(Pulse("pi_pulse", cfg.pi_pulse))
                builder.delay_by_timeline()
                builder.emit(Readout("readout", cfg.readout))
                prog = builder.build()

                run_acquire_reduced(
                    step,
                    prog,
                    soc,
                    reducer=product_sums(prog, (IQ("readout", order=3),)),
                    options=RunOptions(converter=score),
                    rounds=cfg.rounds,
                )

        # 4. Keep candidates, search phases, and measured SNR paired by iteration.
        return JPAOptimizeResult(
            iterations, fluxes, freqs, powers, phases, signals_buffer.array
        )

    def _search_panels(
        self, plots: Plots, name: str, unit: str
    ) -> tuple[Figure, tuple[Axes, ...]]:
        """Lay out search progression and three views of the same measured candidates."""
        figure, _ = plots.subplots(2, 2, num=name, figsize=(9, 6), layout="constrained")
        panels = tuple(figure.axes)
        figure.suptitle("JPA joint search")
        for ax, label in zip(
            panels,
            (
                "Candidate number (count)",
                f"JPA flux-bias value ({unit})",
                "JPA pump RF frequency (MHz)",
                "JPA pump source power (dBm)",
            ),
            strict=True,
        ):
            ax.set(xlabel=label, ylabel="g/e separation score (a.u.)")
            ax.ticklabel_format(axis="x", style="plain", useOffset=False)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=ax is panels[0]))
        return figure, panels

    def _show_search_plot(
        self, context: RunContext, unit: str
    ) -> Callable[[JPAOptimizeResult], None]:
        """Show measured candidate scores and their search stages."""
        figure, axes = self._search_panels(context.plots, "measurement", unit)
        progression = live_line(axes[0])
        axes[0].lines[0].set(marker="None", color="0.5", zorder=1)
        viewers = [live_scatter(ax) for ax in axes]
        colorbar = figure.colorbar(
            axes[0].collections[0], ax=axes, label="Search stage (count)"
        )

        @context.plots.on_plot_thread
        def update(result: JPAOptimizeResult) -> Iterable[Artist]:
            """Update the score trace and stage-colored scatter plots from the copied result."""
            measured = np.isfinite(result.signals)
            if not measured.any():
                return ()

            stages = result.phases[measured].astype(np.float64)
            colorbar.set_ticks(np.unique(stages).tolist())
            candidates = np.arange(1, len(measured) + 1, dtype=np.float64)
            scores = np.abs(result.signals)
            artists: list[Artist] = list(progression.set(candidates, scores))
            for viewer, xs in zip(
                viewers,
                (
                    candidates[measured],
                    result.fluxes[measured],
                    result.freqs[measured],
                    result.powers[measured],
                ),
                strict=True,
            ):
                (scatter,) = viewer.set(xs, scores[measured], colors=stages)
                scatter.set_sizes(np.array([32.0]))
                artists.append(scatter)
            return artists

        figure.show()
        return update

    def analyze(
        self,
        source: RunRecord[JPAOptCfg, JPAOptimizeResult],
        # tolerated: Experiment requires options even when this analysis has no options.
        options: None,  # noqa: ARG002
        *,
        plots: Plots,
    ) -> JPAOptimizeAnalysis:
        """Return the measured candidate with peak SNR and plot four projections.

        Use ``source`` data and None options, with no interpolation. The
        returned flux is a device value, frequency is MHz, and power is dBm.
        All-NaN SNR fails rather than proposing an unmeasured candidate.
        """
        # 1. Choose the highest measured SNR without interpolating a new setting.
        result = source.result

        params = result.params
        phases = result.phases
        signals = result.signals
        snrs = np.abs(signals)

        max_id = np.nanargmax(snrs)
        max_snr = float(snrs[max_id])
        best_params = params[max_id, :]

        # 2. Overlay the selected tuple on the same four views as the live figure.
        unit = source.cfg.flux_unit if source.cfg is not None else "native units"
        unit = "a.u." if unit == "native" else unit
        fig, axes = self._search_panels(plots, "fit", unit)
        measured = np.isfinite(snrs)
        candidates = result.iterations + 1
        axes[0].plot(candidates, snrs, "-", color="0.5", zorder=1)
        stages = phases[measured]
        norm = Normalize(vmin=float(stages.min()), vmax=float(stages.max()))
        best_labels = (
            f"Candidate {max_id + 1}: score = {max_snr:.3g} a.u.",
            f"Selected bias = {best_params[0]:.6g} {unit}",
            f"Selected pump RF = {best_params[1]:.3f} MHz",
            f"Selected pump power = {best_params[2]:.2f} dBm",
        )
        for ax, xs, best_value, label in zip(
            axes,
            (candidates, *params.T),
            (max_id + 1, *best_params),
            best_labels,
            strict=True,
        ):
            ax.scatter(
                xs[measured],
                snrs[measured],
                c=stages,
                cmap="viridis",
                norm=norm,
                marker=".",
                s=32,
            )
            ax.plot(best_value, max_snr, "*", color="C3", markersize=9)
            ax.set_title(label, fontsize=10, loc="left")
        fig.colorbar(
            axes[0].collections[0],
            ax=axes,
            label="Search stage (count)",
            ticks=np.unique(stages),
        )

        return JPAOptimizeAnalysis(
            float(best_params[0]), float(best_params[1]), float(best_params[2])
        )
