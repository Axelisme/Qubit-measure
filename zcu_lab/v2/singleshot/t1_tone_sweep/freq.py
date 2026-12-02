"""Frequency variant of the T1WithToneSweep experiment."""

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


@dataclass(frozen=True, config={"arbitrary_types_allowed": True, "extra": "forbid"})
class T1WithToneSweepFreqAnalyzeOptions:
    """Choose readout correction and axis text for an RF sweep in MHz.

    confusion_matrix is a 3×3 array of readout fractions with prepared rows
    and measured columns in g/e/Other order. None skips correction.
    xlabel replaces only the rate panels' label; an empty string uses
    "Probe frequency (MHz)". No option converts MHz to photons; construction
    rejects unknown fields, including ac_coeff.
    """

    confusion_matrix: NDArray[np.float64] | None = None
    xlabel: str = ""


class T1WithToneSweepFreqCfg(T1WithToneSweepCommonCfg):
    """Require a probe frequency sweep in MHz."""

    freq: Annotated[SweepCfg, FieldMeta(label="Frequency", unit="MHz")]


class T1WithToneSweepFreqExp(T1WithToneSweepBase[T1WithToneSweepFreqCfg]):
    """Measure relaxation versus probe length and probe frequency."""

    Options: ClassVar[type[T1WithToneSweepFreqAnalyzeOptions]] = (
        T1WithToneSweepFreqAnalyzeOptions
    )

    _scan_field: ClassVar[Literal["gain", "freq"]] = "freq"
    _scan_label: ClassVar[str] = "Probe frequency (MHz)"

    AXES_SPEC: ClassVar[AxesSpec[T1WithToneSweepResult, T1WithToneSweepFreqCfg]] = (
        tone_sweep_axes(
            T1WithToneSweepFreqCfg,
            tag="singleshot/t1_tone_sweep/freq",
            outer_axis=AxesSpec.Axis("xs", label="Sweep Value", unit="Hz", scale=1e6),
        )
    )

    def _outer_sweep(self, cfg: T1WithToneSweepFreqCfg) -> SweepCfg:
        return cfg.freq

    def analyze(
        self,
        source: RunRecord[T1WithToneSweepFreqCfg, T1WithToneSweepResult],
        options: T1WithToneSweepFreqAnalyzeOptions,
        *,
        plots: Plots,
    ) -> None:
        """Plot populations and transition rates (µs⁻¹) from complete RF rows.

        Pass an RF sweep record in MHz; its cfg may be None. Both maps and
        rates use the recorded MHz without conversion. The rate panels default
        to "Probe frequency (MHz)"; a nonempty xlabel only overrides the text.
        Only options.confusion_matrix supplies readout correction here. Publish
        the "fit" figure to plots, return None and propagate fitting errors.
        """
        # 1. Fit and plot at the recorded MHz; leave room for RF tick labels.
        result = source.result
        self._analyze_at(
            result,
            result.xs,
            xlabel=options.xlabel or self._scan_label,
            confusion_matrix=options.confusion_matrix,
            plots=plots,
            x_tick_bins=3,
        )
