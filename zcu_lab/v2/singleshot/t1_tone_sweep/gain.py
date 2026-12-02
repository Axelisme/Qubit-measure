"""Gain variant of the T1WithToneSweep experiment."""

from typing import Annotated, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic.dataclasses import dataclass
from zcu_tools.cfg_model import FieldMeta
from zcu_tools.experiment import AxesSpec
from zcu_tools.experiment.records import RunRecord
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import SweepCfg

from .core import (
    T1WithToneSweepBase,
    T1WithToneSweepCommonCfg,
    T1WithToneSweepResult,
    tone_sweep_axes,
)


@dataclass(frozen=True, config={"arbitrary_types_allowed": True})
class T1WithToneSweepGainAnalyzeOptions:
    """Choose a gain calibration, readout correction and axis text.

    ac_coeff is the optional AC-Stark calibration in photons per gain².
    None keeps gain with the label "Probe gain (a.u.)"; a coefficient uses
    ac_coeff × gain² with the label "Mean cavity photon number (count)".
    confusion_matrix is a 3×3 array of readout fractions with prepared rows
    and measured columns in g/e/Other order. None skips correction.
    xlabel replaces only the rate panels' label; an empty string uses the default.
    """

    ac_coeff: float | None = None
    confusion_matrix: NDArray[np.float64] | None = None
    xlabel: str = ""


class T1WithToneSweepGainCfg(T1WithToneSweepCommonCfg):
    """Require a probe gain sweep in a.u.."""

    gain: Annotated[SweepCfg, FieldMeta(label="Gain", unit="a.u.")]


class T1WithToneSweepGainExp(T1WithToneSweepBase[T1WithToneSweepGainCfg]):
    """Measure relaxation versus probe length and probe gain."""

    Options: ClassVar[type[T1WithToneSweepGainAnalyzeOptions]] = (
        T1WithToneSweepGainAnalyzeOptions
    )

    _scan_field: ClassVar[Literal["gain", "freq"]] = "gain"
    _scan_label: ClassVar[str] = "Probe gain (a.u.)"

    AXES_SPEC: ClassVar[AxesSpec[T1WithToneSweepResult, T1WithToneSweepGainCfg]] = (
        tone_sweep_axes(
            T1WithToneSweepGainCfg,
            tag="singleshot/t1_tone_sweep/gain",
            outer_axis=AxesSpec.Axis("xs", label="Sweep Value", unit="a.u."),
        )
    )

    def _outer_sweep(self, cfg: T1WithToneSweepGainCfg) -> SweepCfg:
        return cfg.gain

    def analyze(
        self,
        source: RunRecord[T1WithToneSweepGainCfg, T1WithToneSweepResult],
        options: T1WithToneSweepGainAnalyzeOptions,
        *,
        plots: Plots,
    ) -> None:
        """Plot populations and transition rates (µs⁻¹) from complete gain rows.

        Pass a gain sweep record in a.u.; its cfg may be None. With no
        coefficient, both maps and rates use gain, labeled "Probe gain (a.u.)".
        With a coefficient they use ac_coeff × gain², labeled "Mean cavity photon
        number (count)". A nonempty xlabel only overrides the displayed label.
        Only options.confusion_matrix supplies readout correction here. Publish
        the "fit" figure to plots, return None and propagate fitting errors.
        """
        # 1. Choose the plotted gain or calibrated photon coordinates.
        result = source.result
        xs = result.xs
        xlabel = self._scan_label
        if options.ac_coeff is not None:
            xs = options.ac_coeff * xs**2
            xlabel = "Mean cavity photon number (count)"

        # 2. Fit and plot the complete rows at the chosen coordinates.
        self._analyze_at(
            result,
            xs,
            xlabel=options.xlabel or xlabel,
            confusion_matrix=options.confusion_matrix,
            plots=plots,
        )
