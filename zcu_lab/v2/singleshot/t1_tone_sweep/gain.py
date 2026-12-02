"""Gain variant of the T1WithToneSweep experiment."""

from typing import Annotated, ClassVar, Literal

import numpy as np
from matplotlib.figure import Figure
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
    complete_sweep_populations,
    fit_transition_rates,
    mesh_edges,
    plot_population_panel,
    plot_rate_panel,
    population_map_grid,
    tone_sweep_axes,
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
    xlabel replaces only the rate panels' label; an empty string uses the default.
    """

    ac_coeff: float | None = None
    confusion_matrix: NDArray[np.float64] | None = None
    xlabel: str = ""


class T1WithToneSweepGainCfg(T1WithToneSweepCommonCfg):
    """Configure a probe gain sweep in a.u.; new runs require nonnegative endpoints."""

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
        source: RunRecord[T1WithToneSweepGainCfg, T1WithToneSweepResult],
        options: T1WithToneSweepGainAnalyzeOptions,
        *,
        plots: Plots,
    ) -> None:
        """Plot populations and transition rates (µs⁻¹) from complete gain rows.

        Pass a gain sweep record in a.u. Maps and rates both use the recorded
        gain by default, labeled "Probe gain (a.u.)". With ac_coeff they both
        use ac_coeff × gain², labeled "Mean cavity photon number (count)".
        A nonempty options.xlabel changes only the rate panels' label.

        Pass the result of readout_confusion_matrix on this run's saved
        cfg.readout as options.confusion_matrix, or None if cfg is missing.
        Publish the "fit" figure to plots and return None. Invalid matrices,
        fitting errors and overlapping complete-row display coordinates raise.
        """
        # 1. Choose the plotted gain or calibrated photon coordinates.
        result = source.result
        xs = result.xs
        xlabel = self._scan_label
        if options.ac_coeff is not None:
            xs = options.ac_coeff * xs**2
            xlabel = "Mean cavity photon number (count)"

        # 2. Correct complete rows and fit both preparations together.
        complete, populations = complete_sweep_populations(
            result, options.confusion_matrix
        )
        centers, maps = population_map_grid(xs, complete, populations, xlabel)
        rates, covariances = fit_transition_rates(result.lengths, populations)
        x_edges = mesh_edges(centers)
        length_edges = mesh_edges(result.lengths)

        # 3. Draw population maps above the three rate comparisons.
        fig = Figure(figsize=(12, 9), layout="tight")
        plots.adopt("fit", fig)
        (ax_gg, ax_ge, ax_go), (ax_eg, ax_ee, ax_eo), (ax_Tg, ax_Te, ax_To) = (
            fig.subplots(3, 3)
        )
        plot_population_panel(ax_gg, x_edges, length_edges, maps[:, 0, :, 0], "Ground")
        plot_population_panel(ax_ge, x_edges, length_edges, maps[:, 0, :, 1], "Excited")
        plot_population_panel(ax_go, x_edges, length_edges, maps[:, 0, :, 2], "Other")
        plot_population_panel(ax_eg, x_edges, length_edges, maps[:, 1, :, 0], "Ground")
        plot_population_panel(ax_ee, x_edges, length_edges, maps[:, 1, :, 1], "Excited")
        plot_population_panel(ax_eo, x_edges, length_edges, maps[:, 1, :, 2], "Other")
        for ax in (ax_gg, ax_ge, ax_go, ax_eg, ax_ee, ax_eo):
            ax.set_xlabel(xlabel)
        ax_gg.set_ylabel("Time (µs)")
        ax_eg.set_ylabel("Time (µs)")

        fit_xs = xs[complete]
        plot_rate_panel(ax_Tg, fit_xs, rates, covariances, ("go", "ge"))
        plot_rate_panel(ax_Te, fit_xs, rates, covariances, ("eo", "eg"))
        plot_rate_panel(ax_To, fit_xs, rates, covariances, ("eo", "go"))
        max_rate = np.nanmax(rates[:, [4, 0, 2, 1]]).item()
        for ax in (ax_Tg, ax_Te, ax_To):
            ax.set(xlabel=options.xlabel or xlabel, ylim=(1e-3, 2 * max_rate))
        ax_Tg.set_ylabel("Rate (µs⁻¹)")

        for ax in fig.axes:
            ax.set_xlim(x_edges[0], x_edges[-1])
            if centers.size == 1:
                ax.set_xticks(centers)
