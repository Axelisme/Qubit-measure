"""Shared records and defaults for the staged T2 curve analysis."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from zcu_tools.resources.qubit_params import T1CurveFit

from .base import T2ChannelCurves
from .fit import ParameterName, T2FitParams, T2FitResult

MechanismName = Literal["flux_noise", "photon_shot_noise"]
MechanismOrParamName = Literal["flux_noise", "photon_shot_noise", "A_phi", "n_th"]
ProbeStatistic = Literal["min", "median", "mean", "p90", "max", "half_flux"]

DisplayFn = Callable[[object], None]

DEFAULT_THERMAL_PROBE_N_TH = (0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2)


@dataclass(frozen=True, slots=True)
class T2CurveContext:
    """Loaded CSV and fluxonium inputs.

    Paths locate source/output files; params=(EJ, EC, EL) uses GHz.
    bare_rf/g are GHz or None when dispersive is
    absent. samples_df/preview retain CSV rows; params_table lists loaded
    inputs; available_columns lists the normalized analysis columns. fluxs is
    the author's finite normalized Phi0 array, one value per source row.
    """

    result_dir: str
    image_dir: str
    samples_filename: str
    params: tuple[float, float, float]
    bare_rf: float | None
    g: float | None
    samples_df: pd.DataFrame
    fluxs: NDArray[np.float64]
    t1_curve_fit: T1CurveFit | None
    params_table: pd.DataFrame
    samples_preview: pd.DataFrame
    available_columns: tuple[str, ...]

    @property
    def photon_shot_noise_enabled(self) -> bool:
        """Whether dispersive bare_rf and g enable the photon channel."""
        return self.bare_rf is not None and self.g is not None


@dataclass(frozen=True, slots=True)
class T2FluxCalibration:
    """T2 row selections using the author flux array in context.

    context owns source rows and normalized flux. t2e_df/t2r_df are the finite
    lifetime subsets; freq_rows contains finite observed f01 rows. summary_table
    reports the source and selected row counts.

    ``t2e_mask`` / ``t2r_mask`` are positional boolean masks with length
    exactly ``len(context.samples_df)``; they are the authoritative T2e/T2r
    selections (stored as copies), so row identity never depends on DataFrame
    index labels and duplicate labels cannot multiply a selection.
    """

    context: T2CurveContext
    t2e_df: pd.DataFrame
    t2r_df: pd.DataFrame
    t2e_mask: NDArray[np.bool_]
    t2r_mask: NDArray[np.bool_]
    freq_rows: pd.DataFrame
    summary_table: pd.DataFrame


@dataclass(frozen=True, slots=True)
class T2CurveData:
    fluxs: NDArray[np.float64]
    f01_mhz: NDArray[np.float64]
    T1_us: NDArray[np.float64]
    T1_err_us: NDArray[np.float64]
    T2e_us: NDArray[np.float64]
    T2e_err_us: NDArray[np.float64]
    gamma_phi_per_us: NDArray[np.float64]
    gamma_phi_err_per_us: NDArray[np.float64] | None
    Tphi_us: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class T2WindowData:
    """Echo rows sorted by integer-aligned normalized flux.

    fluxs is the aligned coordinate, raw_fluxs is author input, and integer_shifts
    gives the added number of periods. f01_mhz uses observed MHz where finite,
    otherwise model MHz; f01_measured distinguishes them. T1_us/T2e_us and their
    *_err_us arrays use us; missing errors are NaN. kept_rows/source_rows count
    in-window/eligible echo rows. All arrays share the sorted row axis.
    """

    fluxs: NDArray[np.float64]
    raw_fluxs: NDArray[np.float64]
    integer_shifts: NDArray[np.float64]
    f01_mhz: NDArray[np.float64]
    f01_measured: NDArray[np.bool_]
    T2e_us: NDArray[np.float64]
    T2e_err_us: NDArray[np.float64]
    T1_us: NDArray[np.float64]
    T1_err_us: NDArray[np.float64]
    kept_rows: int
    source_rows: int


@dataclass(frozen=True, slots=True)
class T2RowDiagnostics:
    """Per-resolved-T2r-row flux/frequency diagnostics keyed by sample position.

    ``sample_indexes`` holds positional row indexes into ``samples_df`` (not
    DataFrame labels), so duplicate labels cannot be ambiguous. Entries follow
    deterministic ``samples_df`` row order, one entry per finite T2r row.
    in_window marks the selected flux window. raw_fluxs is author normalized
    Phi0 input; aligned_fluxs adds integer_shifts periods. f01_observed_mhz
    preserves measured MHz or NaN; f01_model_mhz predicts at aligned_fluxs.
    f01_used_mhz chooses finite observed f01, otherwise model f01; f01_measured
    is True for observed values. No author preprocessing history is inferred.
    """

    sample_indexes: NDArray[np.int64]
    in_window: NDArray[np.bool_]
    f01_observed_mhz: NDArray[np.float64]
    f01_model_mhz: NDArray[np.float64]
    f01_used_mhz: NDArray[np.float64]
    f01_measured: NDArray[np.bool_]
    raw_fluxs: NDArray[np.float64]
    aligned_fluxs: NDArray[np.float64]
    integer_shifts: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class T2DephasingAnalysis:
    """Prepared echo subsets and diagnostics.

    calibration retains row selections. analysis_flux_range is normalized Phi0;
    max_rel_t2e_err/use_weighted_points_only record error filters. window holds
    eligible in-window echo rows; sample keeps positive T1/T2e and fit also
    requires positive pure-dephasing rate and accepted errors. branch_coverage
    counts echo/Ramsey window selection, model f01 and integer shifts;
    half_preview contains rows aligned at half flux. summary_table summarizes
    fit selection. t2r_diagnostics preserves Ramsey source-row positions.
    """

    calibration: T2FluxCalibration
    analysis_flux_range: tuple[float, float]
    max_rel_t2e_err: float
    use_weighted_points_only: bool
    window: T2WindowData
    sample: T2CurveData
    fit: T2CurveData
    branch_coverage: pd.DataFrame
    half_preview: pd.DataFrame
    summary_table: pd.DataFrame
    t2r_diagnostics: T2RowDiagnostics


@dataclass(frozen=True, slots=True)
class T2CurveThermalEstimate:
    half_flux: float
    half_T1_us: float
    half_T2e_us: float
    half_gamma_phi_per_us: float
    half_chi_over_2pi_mhz: float
    half_gamma_per_photon_us: float
    half_equivalent_n_th: float
    fit_peak_equivalent_n_th: float
    fit_peak_flux: float


@dataclass(frozen=True, slots=True)
class T2FluxNoiseProbe:
    data: T2DephasingAnalysis
    readout_kappa_over_2pi_mhz: float
    assumed_n_th: float
    A_phi_init: float
    A_phi_fit: float
    A_phi_stderr: float
    A_phi_upper: float
    domega_dflux: NDArray[np.float64]
    chi_over_2pi_mhz: NDArray[np.float64]
    residual_gamma_phi_per_us: NDArray[np.float64]
    pointwise_table: pd.DataFrame
    summary_table: pd.DataFrame
    fit_result: T2FitResult


@dataclass(frozen=True, slots=True)
class T2PhotonShotNoiseProbe:
    data: T2DephasingAnalysis
    readout_kappa_over_2pi_mhz: float
    assumed_A_phi: float
    n_th_init: float
    n_th_fit: float
    n_th_stderr: float
    n_th_upper: float
    thermal: T2CurveThermalEstimate
    thermal_limit_table: pd.DataFrame
    domega_dflux: NDArray[np.float64]
    chi_over_2pi_mhz: NDArray[np.float64]
    residual_gamma_phi_per_us: NDArray[np.float64]
    pointwise_table: pd.DataFrame
    summary_table: pd.DataFrame
    fit_result: T2FitResult


@dataclass(frozen=True, slots=True)
class T2CombinedFit:
    data: T2DephasingAnalysis
    readout_kappa_over_2pi_mhz: float
    init: T2FitParams
    bounds: Mapping[str, tuple[float, float]] | None
    fixed: tuple[ParameterName, ...]
    fit_result: T2FitResult
    fit_fluxs: NDArray[np.float64]
    fit_T1_us: NDArray[np.float64]
    fit_T1_err_us: NDArray[np.float64]
    fit_T2e_us: NDArray[np.float64]
    fit_T2e_err_us: NDArray[np.float64]
    domega_dflux: NDArray[np.float64]
    chi_over_2pi_mhz: NDArray[np.float64]
    summary_table: pd.DataFrame
    params_table: pd.DataFrame


@dataclass(frozen=True, slots=True)
class T2ChannelAnalysis:
    combined_fit: T2CombinedFit
    curves: T2ChannelCurves
    flux_range: tuple[float, float]
    t_flux_count: int
    summary_table: pd.DataFrame


@dataclass(frozen=True, slots=True)
class T2CurveAnalysisResult:
    """Staged echo-analysis results and figure paths.

    context/calibration/data retain loaded inputs and selected samples.
    flux_probe/combined_fit/channel_analysis contain fits and channel curves.
    photon_probe is None when dispersive inputs are absent; summary_table
    includes that disabled-channel reason. figure_paths maps saved plot names
    to paths, and is empty when figures were not saved.
    """

    context: T2CurveContext
    calibration: T2FluxCalibration
    data: T2DephasingAnalysis
    flux_probe: T2FluxNoiseProbe
    photon_probe: T2PhotonShotNoiseProbe | None
    combined_fit: T2CombinedFit
    channel_analysis: T2ChannelAnalysis
    summary_table: pd.DataFrame
    figure_paths: Mapping[str, str]
