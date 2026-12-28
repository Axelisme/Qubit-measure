"""Gain variant of the T1WithToneSweep experiment."""

from dataclasses import dataclass as result_dataclass
from typing import Annotated, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic.dataclasses import dataclass
from zcu_tools.cfg_model import FieldMeta
from zcu_tools.experiment import DataMeta, RunSpec, VariableAxisSpec
from zcu_tools.experiment.records import RunRecord
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import SweepCfg

from .core import (
    T1WithToneSweepBase,
    T1WithToneSweepCommonCfg,
    T1WithToneSweepResult,
    T1WithToneSweepStats,
    tone_sweep_run_spec,
)


@dataclass(frozen=True, config={"arbitrary_types_allowed": True})
class T1WithToneSweepGainAnalyzeOptions:
    """Choose a gain calibration, readout correction and axis text.

    ac_coeff is the optional AC-Stark calibration in photons per gain².
    None keeps gain with the label "Probe gain (a.u.)"; a coefficient uses
    ac_coeff × gain² with the label "Mean cavity photon number (count)".
    confusion_matrix is a 3×3 array of readout fractions with prepared rows
    and measured columns in g/e/Other order. Obtain it with
    readout_confusion_matrix from the same run's saved cfg.readout, not current
    settings. The reader returns None for missing or singular saved calibration;
    None skips correction.
    xlabel replaces only the rate axis label; an empty string uses the default.
    """

    ac_coeff: float | None = None
    confusion_matrix: NDArray[np.float64] | None = None
    xlabel: str = ""


class T1WithToneSweepGainCfg(T1WithToneSweepCommonCfg):
    """Configure a probe gain sweep in a.u.; new runs require nonnegative endpoints."""

    gain: Annotated[SweepCfg, FieldMeta(label="Gain", unit="a.u.")]


@result_dataclass(frozen=True)
class T1WithToneSweepGainResult(T1WithToneSweepResult):
    """T1 tone sweep with probe gain in a.u. as the outer coordinate."""

    xs: Annotated[NDArray[np.float64], DataMeta("Gain", unit="a.u.")]
    stats: Annotated[
        T1WithToneSweepStats,
        DataMeta(
            "Class counts",
            dims=("Gain", "Initial State", "Time", "Readout class"),
            unit="count",
        ),
    ]


class T1WithToneSweepGainExp(
    T1WithToneSweepBase[T1WithToneSweepGainResult, T1WithToneSweepGainCfg]
):
    """Measure relaxation versus probe length and probe gain."""

    Options: ClassVar[type[T1WithToneSweepGainAnalyzeOptions]] = (
        T1WithToneSweepGainAnalyzeOptions
    )

    _scan_field: ClassVar[Literal["gain", "freq"]] = "gain"
    _scan_label: ClassVar[str] = "Probe gain (a.u.)"
    _title: ClassVar[str] = "Single-shot T1 gain sweep"

    RUN_SPEC: ClassVar[RunSpec[T1WithToneSweepGainResult, T1WithToneSweepGainCfg]] = (
        tone_sweep_run_spec(
            T1WithToneSweepGainResult,
            T1WithToneSweepGainCfg,
            tag="singleshot/t1_tone_sweep/gain",
            outer_axis=VariableAxisSpec(
                field_name="xs", label="Sweep Value", unit="a.u."
            ),
        )
    )

    def _outer_sweep(self, cfg: T1WithToneSweepGainCfg) -> SweepCfg:
        sweep = cfg.gain
        # ADR-0073: Check both endpoints in Run, not in the Form or saved cfg.
        if sweep.start < 0 or sweep.stop < 0:
            raise ValueError(
                "Probe gain sweep endpoints must be nonnegative (≥ 0 a.u.); "
                f"got start={sweep.start:g}, stop={sweep.stop:g}"
            )
        return sweep

    def analyze(
        self,
        source: RunRecord[T1WithToneSweepGainCfg, T1WithToneSweepGainResult],
        options: T1WithToneSweepGainAnalyzeOptions,
        *,
        plots: Plots,
    ) -> None:
        """Plot populations and transition rates (µs⁻¹) from complete gain rows.

        Pass a gain sweep record in a.u. Maps and rates both use the recorded
        gain by default, labeled "Probe gain (a.u.)". With ac_coeff they both
        use ac_coeff × gain², labeled "Mean cavity photon number (count)".
        A nonempty options.xlabel changes only the rate axis label.

        Pass the result of readout_confusion_matrix on this run's saved
        cfg.readout as options.confusion_matrix, or None if cfg is missing.
        Publish "populations" (maps) and "fit" (rates) to plots and return None.
        Invalid matrices, fitting errors and overlapping complete-row display
        coordinates raise.
        """
        # 1. Choose the plotted gain or calibrated photon coordinates.
        result = source.result
        xs = result.xs
        xlabel = self._scan_label
        if options.ac_coeff is not None:
            xs = options.ac_coeff * xs**2
            xlabel = "Mean cavity photon number (count)"

        self._analyze_sweep(
            result, xs, xlabel, options.confusion_matrix, options.xlabel, plots=plots
        )
