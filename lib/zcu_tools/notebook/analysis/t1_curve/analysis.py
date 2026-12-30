"""T1 probes, fit and model curves on a plain samples table.

samples has one row per measurement: flux in Phi0 and t1_us, with optional
t1_err_us and freq_mhz. params is (EJ, EC, EL) in GHz. Temp is in K.
"""

from collections.abc import Mapping
from functools import lru_cache
from typing import Literal, Unpack

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar

from zcu_tools.notebook.analysis.fit_tools import (
    FitOptions,
    MeasurementErrorPolicy,
    NoiseFit,
    Resonator,
    build_flux_residual_weights,
    fit_noise,
    predict_f01_mhz,
    resolve_measurement_errors,
)
from zcu_tools.progress_bar import make_pbar
from zcu_tools.simulate.fluxonium import (
    calculate_n_oper_vs_flux,
    calculate_phi_oper_vs_flux,
    calculate_purcell_t1_vs_flux,
)

from .forward import predict_manifold_t1
from .Qcap import calc_cap_dipole, calc_Qcap_vs_omega
from .Qind import calc_ind_dipole, calc_Qind_vs_omega
from .Qqp import calc_qp_dipole, calc_qp_oper, calc_Qqp_vs_omega
from .utils import freq2omega

type Params = tuple[float, float, float]
type Noise = Literal["Q_cap", "x_qp", "Q_ind"]
type Temperature = float | NDArray[np.float64]

CHANNELS: Mapping[str, str] = {
    "Q_cap": "t1_capacitive",
    "x_qp": "t1_quasiparticle_tunneling",
    "Q_ind": "t1_inductive",
}


def t1_arrays(
    samples: pd.DataFrame,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return flux in Phi0, T1 in ns and its error in ns, NaN where not given.

    Rows without a flux or a positive t1_us raise ValueError naming their labels.
    """
    bad = ~(np.isfinite(samples["flux"]) & (samples["t1_us"] > 0))
    if bad.any():
        raise ValueError(
            f"rows {samples.index[bad].tolist()} need a flux and a positive t1_us; "
            "fill or drop them"
        )
    has_errors = "t1_err_us" in samples
    errors = samples["t1_err_us"] if has_errors else pd.Series(np.nan, samples.index)
    return (
        samples["flux"].to_numpy(np.float64),
        1e3 * samples["t1_us"].to_numpy(np.float64),
        1e3 * errors.to_numpy(np.float64),
    )


@lru_cache(maxsize=64)
def _purcell_t1(
    params: Params,
    fluxs: tuple[float, ...],
    resonator: tuple[float, float, float],
    Temp: float,
) -> tuple[float, ...]:
    bare_rf, g, kappa = resonator
    limit = calculate_purcell_t1_vs_flux(
        np.array(fluxs),
        bare_rf=bare_rf,
        kappa=kappa,
        g=g,
        Temp=Temp,
        params=params,
        progress=False,
    )
    return tuple(map(float, limit))


def purcell_t1_ns(
    params: Params, fluxs: NDArray[np.float64], purcell: Resonator, Temp: Temperature
) -> NDArray[np.float64]:
    """Return the Purcell limit of T1 in ns at every flux.

    Temp is the bath temperature unless purcell has its own. One Temp per flux
    cannot describe a single bath, so it raises ValueError without that entry.
    Results are cached because a fit asks for the same fluxes many times.
    """
    bath = purcell.get("Temp", Temp)
    if np.ndim(bath):
        raise ValueError("purcell needs its own Temp when Temp varies per point")
    resonator = (purcell["bare_rf"], purcell["g"], purcell["kappa"])
    return np.array(
        _purcell_t1(params, tuple(map(float, fluxs)), resonator, float(bath))
    )


def purcell_Temp_limit(
    samples: pd.DataFrame,
    params: Params,
    purcell: Resonator,
    *,
    Temp_range: tuple[float, float] = (10e-3, 300e-3),
    tolerance: float = 1e-3,
) -> float:
    """Return the highest Temp in K whose Purcell limit stays above every T1.

    purcell's own Temp is ignored. The search bisects Temp_range until the
    closest limit is within tolerance (relative) of its measured T1, showing a
    progress bar because every step simulates all fluxes. It returns the upper
    end when even that temperature explains no sample, and raises ValueError
    when the lower end already limits one.
    """
    fluxs, T1s, _ = t1_arrays(samples)
    resonator: Resonator = {
        "bare_rf": purcell["bare_rf"],
        "g": purcell["g"],
        "kappa": purcell["kappa"],
    }

    def margin(Temp: float) -> float:
        limit = purcell_t1_ns(params, fluxs, resonator, Temp)
        return float(np.min(np.log(limit / T1s)))

    low, high = Temp_range
    if margin(low) < 0:
        raise ValueError(
            "the Purcell T1 is already below a measured T1 at Temp_range[0]"
        )
    if margin(high) >= 0:
        return high
    steps = 12
    bar = make_pbar(desc="Purcell Temp limit", total=steps, leave=False)
    try:
        for _ in range(steps):
            middle = 0.5 * (low + high)
            value = margin(middle)
            bar.update()
            if abs(value) <= tolerance:
                return middle
            low, high = (middle, high) if value >= 0 else (low, middle)
    finally:
        bar.close()
    return low


def _pointwise(
    samples: pd.DataFrame,
    params: Params,
    noise: Noise,
    Temp: Temperature,
    purcell: Resonator | None,
    omega_range: tuple[float | None, float | None],
) -> pd.DataFrame:
    """Return the probe_t1 table, which may be empty."""
    fluxs, T1s, errors = t1_arrays(samples)
    f01 = predict_f01_mhz(params, fluxs)
    if "freq_mhz" in samples:
        f01 = np.where(samples["freq_mhz"].notna(), samples["freq_mhz"], f01)
    omega = freq2omega(1e-3 * np.asarray(f01, dtype=np.float64))
    if purcell is not None:
        rate = 1 / T1s - 1 / purcell_t1_ns(params, fluxs, purcell, Temp)
        rate[rate <= 0] = np.nan  # Purcell alone already explains these points.
        T1s, errors = 1 / rate, errors / T1s**2 / rate**2
    if noise == "Q_cap":
        _, elements = calculate_n_oper_vs_flux(params, fluxs)
        quality, dipole = calc_Qcap_vs_omega, calc_cap_dipole
    elif noise == "Q_ind":
        _, elements = calculate_phi_oper_vs_flux(params, fluxs)
        quality, dipole = calc_Qind_vs_omega, calc_ind_dipole
    else:
        elements = np.array(
            [calc_qp_oper(params, float(flux)) for flux in fluxs], dtype=np.complex128
        )
        quality, dipole = calc_Qqp_vs_omega, calc_qp_dipole
    Q, Q_err = quality(params, omega, T1s, elements, errors, Temp)
    table = pd.DataFrame(
        {
            "flux": fluxs,
            "omega": omega,
            "t1_us": 1e-3 * T1s,
            "t1_err_us": 1e-3 * errors,
            "dipole": dipole(params, elements, omega, Temp),
            "Q": Q,
            "Q_err": Q_err,
        },
        index=samples.index,
    )
    low, high = omega_range
    return table.loc[
        np.isfinite(table["Q"])
        & (table["Q"] > 0)
        & (table["omega"] >= (-np.inf if low is None else low))
        & (table["omega"] <= (np.inf if high is None else high))
    ]


def probe_t1(
    samples: pd.DataFrame,
    params: Params,
    noise: Noise,
    *,
    Temp: Temperature,
    purcell: Resonator | None = None,
    omega_range: tuple[float | None, float | None] = (None, None),
) -> pd.DataFrame:
    """Explain every T1 with one mechanism alone.

    The table keeps the row labels and has flux, omega (rad/ns), t1_us and
    t1_err_us after Purcell subtraction, dipole and Q with Q_err; x_qp is 1/Q.
    Q inverts the 0-1 pair lifetime, so treat it as a start value when higher
    levels take part. Rows outside omega_range and rows that Purcell alone
    explains are dropped; ValueError if none remain. Temp is one value or one
    per row; search_probe_Temp finds one when it is unknown.
    """
    table = _pointwise(samples, params, noise, Temp, purcell, omega_range)
    if table.empty:
        raise ValueError(f"no positive {noise} points in omega_range")
    return table


def search_probe_Temp(
    samples: pd.DataFrame,
    params: Params,
    noise: Noise,
    bounds: tuple[float, float],
    *,
    purcell: Resonator | None = None,
    omega_range: tuple[float | None, float | None] = (None, None),
) -> float:
    """Return the temperature in K within bounds at which probe_t1 spreads Q least.

    The other arguments are those of probe_t1. ValueError if no sample can be
    explained at the result.
    """

    def spread_of_Q(Temp: float) -> float:
        table = _pointwise(samples, params, noise, Temp, purcell, omega_range)
        return np.inf if table.empty else float(np.std(table["Q"].to_numpy()))

    search = minimize_scalar(
        spread_of_Q, bounds=bounds, method="bounded", options={"xatol": 1e-7}
    )
    if not np.isfinite(search.fun):
        raise ValueError(f"no positive {noise} points in omega_range")
    return float(search.x)


def spread(table: pd.DataFrame, noise: Noise) -> tuple[float, float, float]:
    """Return -2 sigma, center and +2 sigma of a probe table, log-normally.

    Values are Q_cap, Q_ind or x_qp itself, whichever the table was made for.
    """
    logs = np.log(1 / table["Q"] if noise == "x_qp" else table["Q"])
    center, sigma = float(logs.mean()), float(logs.std(ddof=0))
    return (
        float(np.exp(center - 2 * sigma)),
        float(np.exp(center)),
        float(np.exp(center + 2 * sigma)),
    )


def fit_t1(
    samples: pd.DataFrame,
    params: Params,
    init: Mapping[str, Temperature],
    *,
    purcell: Resonator | None = None,
    errors: MeasurementErrorPolicy | None = None,
    **options: Unpack[FitOptions],
) -> NoiseFit:
    """Fit the multilevel T1 model to every sample, in log T1.

    init gives Temp and a start value for each mechanism to include: Q_cap,
    x_qp, Q_ind. Temp may also be one known temperature per row; it is then held
    and left out of the result, and purcell needs its own Temp. errors decides how
    missing t1_err_us are filled; its floors and fallback are in ns. options are
    the FitOptions: bounds, fixed, loss, weighting and max_nfev. The result table
    has t1_us and model in us. Unknown mechanisms and rows without a flux or a
    positive t1_us raise ValueError.
    """
    fluxs, T1s, T1errs = t1_arrays(samples)
    noises = tuple(name for name in init if name != "Temp")
    if "Temp" not in init or not noises or set(noises) - set(CHANNELS):
        raise ValueError(
            f"init needs Temp and at least one of {list(CHANNELS)}, not {list(init)}"
        )
    Temps = init["Temp"]
    per_sample = np.ndim(Temps) > 0
    if per_sample and np.shape(Temps) != fluxs.shape:
        raise ValueError("Temp needs one value per row, or a single value")
    weights = build_flux_residual_weights(fluxs, options.get("weighting"))
    effective = resolve_measurement_errors(
        T1s, T1errs, policy=errors, flux_weights=weights, name="t1_err_us"
    ).effective_errors
    # Rows without any error estimate weigh as a log error of 1.
    sigma = np.where(np.isnan(effective), 1.0, effective / T1s)

    def model(values: Mapping[str, float]) -> NDArray[np.float64]:
        Temp = Temps if per_sample else values["Temp"]
        channels = [(CHANNELS[name], {name: values[name]}) for name in noises]
        rate = 1 / predict_manifold_t1(params, fluxs, channels, Temp).T1_ns
        if purcell is not None:
            rate += 1 / purcell_t1_ns(params, fluxs, purcell, Temp)
        return 1e-3 / rate

    return fit_noise(
        model,
        lambda t1_us: np.log(1e3 * t1_us / T1s) / sigma,
        samples.loc[:, ["flux", "t1_us"]],
        {name: float(init[name]) for name in init if name != "Temp" or not per_sample},
        **options,
    )


def t1_curves(
    params: Params,
    values: Mapping[str, Temperature],
    fluxs: NDArray[np.float64],
    *,
    purcell: Resonator | None = None,
) -> pd.DataFrame:
    """Return the model on fluxs: one row per flux, lifetimes in us.

    values holds Temp (one value, or one per flux) and the mechanisms to
    include, such as NoiseFit.values. Columns are flux, the total t1_us,
    secondary_fraction, one T1 per mechanism and Purcell when given.
    secondary_fraction is the signed share of the second decay mode before
    Purcell; above 0.1 a single measured T1 is ambiguous. Mechanism curves do
    not add up as rates, because each one selects its own dominant mode.
    """
    Temp = values["Temp"]
    channels = {
        name: (channel, {name: float(values[name])})
        for name, channel in CHANNELS.items()
        if name in values
    }
    total = predict_manifold_t1(params, fluxs, list(channels.values()), Temp)
    curves = pd.DataFrame(
        {
            "flux": fluxs,
            "t1_us": 1e-3 * total.T1_ns,
            "secondary_fraction": total.secondary_fractions,
        }
    )
    for name, channel in channels.items():
        # One mechanism is the total already; one Temp per flux makes it slow to repeat.
        alone = (
            total
            if len(channels) == 1
            else predict_manifold_t1(params, fluxs, [channel], Temp)
        )
        curves[name] = 1e-3 * alone.T1_ns
    if purcell is not None:
        curves["Purcell"] = 1e-3 * purcell_t1_ns(params, fluxs, purcell, Temp)
        curves["t1_us"] = 1 / (1 / curves["t1_us"] + 1 / curves["Purcell"])
    return curves
