from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated, ClassVar

import numpy as np
from matplotlib.patches import Polygon
from numpy.typing import NDArray
from pydantic.dataclasses import dataclass as pydantic_dataclass
from zcu_tools.analysis.singleshot import classify_result
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.experiment import BaseResult, DataMeta, Experiment, RunSpec
from zcu_tools.experiment.axes_spec import AxesSpec
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.v2.runtime import RunOptions, run_acquire_shots
from zcu_tools.experiment.v2.runtime.schedule import Schedule, SignalBuffer
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import Pulse, Readout, Reset, TimelineBuilder
from zcu_tools.program.v2.modules.readout import PulseReadoutCfg, circle_classifier

from zcu_lab.v2.singleshot._calibration_labber import raw_iq_labber_variables
from zcu_lab.v2.support.singleshot.util import raw_shots_to_signal


@dataclass(frozen=True)
class CheckResult(BaseResult):
    """Raw complex IQ and its zero-based shot coordinate, with NaNs left in place."""

    shots: Annotated[NDArray[np.int64], DataMeta("shot", unit="point")]
    signals: Annotated[
        NDArray[np.complex128], DataMeta("Signal", dims=("shot",), unit="a.u.")
    ]


@pydantic_dataclass(frozen=True, config={"arbitrary_types_allowed": True})
class CheckAnalyzeOptions:
    max_point: int = 5000


class CheckCfg(ConfigBase):
    reset: Annotated[
        Reset.Cfg | None,
        FieldMeta(
            label="Reset",
            description="Select the reset module applied before preparation, or leave empty to skip reset.",
        ),
    ] = None
    init_pulse: Annotated[
        Pulse.Cfg | None,
        FieldMeta(
            label="Initial preparation pulse",
            description="Select the pulse applied before the probe, or leave empty to omit it.",
        ),
    ] = None
    probe_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit probe pulse",
            description="Enter the qubit pulse applied before collecting the IQ cloud.",
        ),
    ]
    readout: Annotated[
        Readout.Cfg,
        FieldMeta(
            label="Readout",
            description="Enter the readout module applied at the end of the shot.",
        ),
    ]
    shots: Annotated[
        int,
        FieldMeta(
            label="Shots",
            unit="count",
            description="Enter the number of IQ readouts after the same preparation.",
        ),
    ]
    relax_delay: Annotated[
        float,
        FieldMeta(
            label="Relax delay",
            unit="µs",
            decimals=3,
            description="Delay after each shot.",
        ),
    ]


_NATIVE_V3 = AxesSpec(
    axes=(AxesSpec.Axis("shots", label="shot", unit="point", dtype=np.int64),),
    z=AxesSpec.Z("signals", label="Signal", unit="a.u.", dtype=np.complex128),
    result_type=CheckResult,
    cfg_type=CheckCfg,
    cfg_schema_version="4.0",
    tag="singleshot/check",
)


class CheckExp(Experiment[CheckResult, CheckCfg]):
    Options: ClassVar[type[CheckAnalyzeOptions]] = CheckAnalyzeOptions

    RUN_SPEC: ClassVar[RunSpec[CheckResult, CheckCfg]] = RunSpec(
        tag=_NATIVE_V3.tag,
        result_type=CheckResult,
        cfg_type=CheckCfg,
        cfg_schema_version=_NATIVE_V3.cfg_schema_version,
        native_v3=_NATIVE_V3,
        labber_builder=raw_iq_labber_variables,
    )

    def run(self, cfg: CheckCfg, *, context: RunContext) -> CheckResult:
        """Collect an IQ cloud after a fixed qubit preparation and probe.

        Repeat optional reset, optional init pulse, probe pulse, then readout
        for cfg.shots shots. Return shot indices and one complex IQ per shot,
        not an averaged response. Analyze uses the saved readout's circle
        to inspect preparation and readout separation. Raw Run needs no classifier.

        Acquisition uses one round and cfg.shots reps on a copied cfg, and
        raw-shot conversion requires exactly one readout channel.
        """

        # 1. Keep individual shots with a separate raw-shot program configuration.
        soc, soccfg = context.soc, context.soccfg
        cfg = deepcopy(cfg)

        figure, ax = context.plots.subplots(num="measurement", layout="constrained")

        @context.plots.on_plot_thread
        def update(signals: NDArray[np.complex128]):
            """Draw the retained IQ cloud without assuming a classifier."""
            ax.clear()
            finite = np.isfinite(signals)
            ax.scatter(signals[finite].real, signals[finite].imag, s=4, alpha=0.4)
            ax.set(
                xlabel="IQ in-phase I (a.u.)",
                ylabel="IQ quadrature Q (a.u.)",
                title="Single-shot check",
            )
            ax.set_aspect("equal", adjustable="datalim")
            return (figure,)

        figure.show()
        signals_buffer = SignalBuffer((cfg.shots,), on_update=update)
        with Schedule(signals_buffer, scope=context.scope) as sched:
            # Prepare the same state for every shot before probing and readout.
            builder = TimelineBuilder(
                soccfg,
                reps=cfg.shots,
                relax_delay=cfg.relax_delay,
            )
            if cfg.reset is not None:
                builder.emit(Reset("reset", cfg.reset))
            builder.emit(Pulse("init_pulse", cfg.init_pulse))
            builder.emit(Pulse("probe_pulse", cfg.probe_pulse))
            builder.emit(Readout("readout", cfg.readout))
            program = builder.build()

            # Retain raw IQ; an interrupted acquisition leaves missing data.
            shots = run_acquire_shots(
                sched, program, soc, options=RunOptions(progress=True)
            )
            if shots is not None:
                signals_buffer.set(raw_shots_to_signal(shots, program)[0])
        signals = signals_buffer.array

        shots = np.arange(cfg.shots, dtype=np.int64)
        return CheckResult(shots=shots, signals=signals)

    def analyze(
        self,
        source: RunRecord[CheckCfg, CheckResult],
        options: CheckAnalyzeOptions,
        *,
        plots: Plots,
    ) -> None:
        """Publish a classified IQ scatter from saved cfg, returning no fit.

        source supplies raw ADC/length IQ and the sole ADC's circle, without
        subtracting offset. options.max_point bounds displayed points. Missing
        cfg/classifier, linear, multiple ADCs or missing radius raise ValueError;
        missing radius prompts GE Post. No captured or live point fills gaps.
        """
        # 1. Require the saved circle classifier to estimate G/E/Other shot fractions.
        signals = source.result.signals
        if source.cfg is None:
            raise ValueError("Check analysis requires saved readout cfg")
        readout = source.cfg.readout
        if isinstance(readout, PulseReadoutCfg):
            ro_ch = readout.ro_ch
        else:
            if len(readout.tones) != 1:
                raise ValueError("Check analysis requires exactly one readout ADC")
            ro_ch = readout.tones[0].ro_ch
        classifier = circle_classifier(readout, ro_ch=ro_ch)
        if classifier.radius is None:
            raise ValueError("Check analysis requires radius; run singleshot GE Post")
        g_center, e_center, radius = (
            classifier.g_center,
            classifier.e_center,
            classifier.radius,
        )
        _, ax = plots.subplots(num="fit", figsize=(6, 6), layout="constrained")

        mask_g, mask_e, mask_o = classify_result(signals, g_center, e_center, radius)
        ng = mask_g.sum() / signals.shape[0]
        ne = mask_e.sum() / signals.shape[0]
        no = mask_o.sum() / signals.shape[0]

        colors = np.full(signals.shape, "gray", dtype=object)
        colors[mask_g] = "blue"
        colors[mask_e] = "red"
        colors[mask_o] = "green"

        # 2. Limit scatter density without downsampling the reported populations.
        num_sample = signals.shape[0]
        downsample_num = min(options.max_point, num_sample)
        downsample_mask = np.arange(0, num_sample, max(1, num_sample // downsample_num))
        downsample_signals = signals[downsample_mask]
        ax.scatter(
            downsample_signals.real,
            downsample_signals.imag,
            c=colors[downsample_mask].tolist(),
            s=1,
            alpha=0.5,
        )

        # 3. Expose the saved centers and circular decision boundaries in IQ space.
        ax.plot(
            g_center.real,
            g_center.imag,
            markerfacecolor="b",
            label="Ground",
            linestyle=":",
            color="k",
            marker="o",
            markersize=5,
        )
        ax.plot(
            e_center.real,
            e_center.imag,
            markerfacecolor="r",
            label="Excited",
            linestyle=":",
            color="k",
            marker="o",
            markersize=5,
        )
        separation = abs(e_center - g_center)
        axis = (e_center - g_center) / separation
        cut_angle = (
            np.arccos(separation / (2 * radius)) if radius > separation / 2 else 0.0
        )
        angles = np.linspace(cut_angle, 2 * np.pi - cut_angle, 361)
        for center, direction, color in ((g_center, axis, "b"), (e_center, -axis, "r")):
            boundary = center + direction * radius * np.exp(1j * angles)
            ax.add_patch(
                Polygon(
                    np.column_stack((boundary.real, boundary.imag)),
                    closed=True,
                    color=color,
                    fill=False,
                    linestyle="--",
                )
            )

        ax.set_aspect("equal")
        ax.legend(title="Saved decision circle centers", loc="upper right")
        ax.set_xlabel("IQ in-phase I (a.u.)")
        ax.set_ylabel("IQ quadrature Q (a.u.)")
        ax.set_title(
            "Single-shot check\n"
            f"P(g) = {ng:.1%} · P(e) = {ne:.1%} · P(other) = {no:.1%}"
        )
