"""Frequency variant of the T1WithToneSweep experiment."""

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


@dataclass(frozen=True, config={"arbitrary_types_allowed": True, "extra": "forbid"})
class T1WithToneSweepFreqAnalyzeOptions:
    """Choose readout correction and axis text for an RF sweep in MHz.

    confusion_matrix is a 3×3 array of readout fractions with prepared rows
    and measured columns in g/e/Other order. Obtain it with
    readout_confusion_matrix from the same run's saved cfg.readout, not current
    settings. The reader returns None for missing or singular saved calibration;
    None skips correction.
    Maps and rates default to "Probe frequency (MHz)". A nonempty xlabel
    replaces only the rate axis label. No option converts MHz to photons;
    construction rejects unknown fields, including ac_coeff.
    """

    confusion_matrix: NDArray[np.float64] | None = None
    xlabel: str = ""


class T1WithToneSweepFreqCfg(T1WithToneSweepCommonCfg):
    """Require a probe frequency sweep in MHz."""

    freq: Annotated[SweepCfg, FieldMeta(label="Frequency", unit="MHz")]


@result_dataclass(frozen=True)
class T1WithToneSweepFreqResult(T1WithToneSweepResult):
    """T1 tone sweep with probe RF frequency in MHz as the outer coordinate."""

    xs: Annotated[NDArray[np.float64], DataMeta("Frequency", unit="MHz")]
    stats: Annotated[
        T1WithToneSweepStats,
        DataMeta(
            "Class counts",
            dims=("Frequency", "Initial State", "Time", "Readout class"),
            unit="count",
        ),
    ]


class T1WithToneSweepFreqExp(
    T1WithToneSweepBase[T1WithToneSweepFreqResult, T1WithToneSweepFreqCfg]
):
    """Measure relaxation versus probe length and probe frequency."""

    Options: ClassVar[type[T1WithToneSweepFreqAnalyzeOptions]] = (
        T1WithToneSweepFreqAnalyzeOptions
    )

    _scan_field: ClassVar[Literal["gain", "freq"]] = "freq"
    _scan_label: ClassVar[str] = "Probe frequency (MHz)"
    _title: ClassVar[str] = "Single-shot T1 frequency sweep"

    RUN_SPEC: ClassVar[RunSpec[T1WithToneSweepFreqResult, T1WithToneSweepFreqCfg]] = (
        tone_sweep_run_spec(
            T1WithToneSweepFreqResult,
            T1WithToneSweepFreqCfg,
            tag="singleshot/t1_tone_sweep/freq",
            outer_axis=VariableAxisSpec(
                field_name="xs", label="Sweep Value", unit="Hz", scale=1e6
            ),
        )
    )

    def _outer_sweep(self, cfg: T1WithToneSweepFreqCfg) -> SweepCfg:
        return cfg.freq

    def analyze(
        self,
        source: RunRecord[T1WithToneSweepFreqCfg, T1WithToneSweepFreqResult],
        options: T1WithToneSweepFreqAnalyzeOptions,
        *,
        plots: Plots,
    ) -> None:
        """Plot populations and transition rates (µs⁻¹) from complete RF rows.

        Pass an RF sweep record in MHz. Maps and rates use the recorded MHz
        without conversion, labeled "Probe frequency (MHz)". A nonempty
        options.xlabel changes only the rate axis label.

        Pass the result of readout_confusion_matrix on this run's saved
        cfg.readout as options.confusion_matrix, or None if cfg is missing.
        Publish "populations" (maps) and "fit" (rates) to plots and return None.
        Invalid matrices, fitting errors and overlapping complete-row display
        coordinates raise.
        """
        # 1. Use the recorded RF coordinates in MHz.
        result = source.result
        xs = result.xs
        xlabel = self._scan_label

        self._analyze_sweep(
            result, xs, xlabel, options.confusion_matrix, options.xlabel, plots=plots
        )
