"""Echo T2 probes, fit and limits on a plain samples table.

samples has one row per flux: flux in Phi0, t1_us and t2e_us, with optional
t1_err_us and t2e_err_us. params is (EJ, EC, EL) in GHz. Rates are pure
dephasing in 1/us. The mechanisms are A_phi, 1/f flux noise in Phi0/sqrt(Hz),
and n_th, the residual photon number of the readout resonator.
"""

from collections.abc import Mapping
from typing import Literal, Unpack

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from zcu_tools.notebook.analysis.fit_tools import (
    FitOptions,
    MeasurementErrorPolicy,
    NoiseFit,
    Resonator,
    build_flux_residual_weights,
    fit_noise,
    predict_domega_dflux,
    resolve_measurement_errors,
)
from zcu_tools.simulate.dephasing import (
    flux_noise_gamma_phi_per_us,
    thermal_photon_gamma_phi_per_us,
)
from zcu_tools.simulate.fluxonium import calculate_dispersive_vs_flux_fast

type Params = tuple[float, float, float]
type Dephasing = Literal["A_phi", "n_th"]


def pair_t1_t2(samples: pd.DataFrame) -> pd.DataFrame:
    """Return the T1 and echo T2 measured at the same flux in one row, sorted by flux.

    Every row that has both, as workflows write, is kept. The other rows are
    single Runs: where their flux agrees to 1e-4 Phi0, the first T1 and the first
    T2 are joined, each with its own error. A flux with only one of them has NaN
    for the other. Columns are flux, t1_us, t1_err_us, t2e_us and t2e_err_us;
    error columns that samples does not have are NaN. Rows without flux are left out.
    """
    t1, t2 = ["flux", "t1_us", "t1_err_us"], ["flux", "t2e_us", "t2e_err_us"]
    missing = {"flux", "t1_us", "t2e_us"} - set(samples)
    if missing:
        raise ValueError(f"samples has no {sorted(missing)}")
    order = [*t1, *t2[1:]]
    table = samples.reindex(columns=order).astype(np.float64).dropna(subset=["flux"])
    both = table["t1_us"].notna() & table["t2e_us"].notna()
    single = table.loc[~both].assign(point=table["flux"].round(4))

    def first(name: str, columns: list[str]) -> pd.DataFrame:
        rows = single.dropna(subset=[name]).drop_duplicates("point")
        return rows.set_index("point").loc[:, columns]

    joined = first("t2e_us", t2).combine_first(first("t1_us", t1))
    pairs = pd.concat([table.loc[both], joined.loc[:, order]])
    return pairs.sort_values("flux", kind="stable", ignore_index=True)


def t2_rates(
    params: Params,
    fluxs: NDArray[np.float64],
    values: Mapping[str, float],
    resonator: Resonator | None = None,
) -> pd.DataFrame:
    """Return the dephasing rate on fluxs, one column per mechanism in values.

    Every rate is proportional to its value. n_th without resonator, and names
    other than A_phi and n_th, raise ValueError.
    """
    unknown = set(values) - {"A_phi", "n_th"}
    if unknown:
        raise ValueError(f"{sorted(unknown)} are not A_phi or n_th")
    rates = pd.DataFrame(index=range(len(fluxs)))
    if "A_phi" in values:
        rates["A_phi"] = flux_noise_gamma_phi_per_us(
            values["A_phi"], predict_domega_dflux(params, fluxs)
        )
    if "n_th" in values:
        if resonator is None:
            raise ValueError("n_th needs resonator")
        ground, excited = calculate_dispersive_vs_flux_fast(
            params,
            fluxs,
            resonator["bare_rf"],
            resonator["g"],
            res_dim=5,
            qub_dim=15,
            return_dim=2,
        )
        rates["n_th"] = thermal_photon_gamma_phi_per_us(
            values["n_th"],
            kappa_over_2pi_mhz=1e3 * resonator["kappa"],
            chi_over_2pi_mhz=1e3 * np.abs(excited - ground),
        )
    return rates


def _measured(
    samples: pd.DataFrame,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return flux, T1 and echo T2; ValueError names rows that miss one of them."""
    bad = ~(
        np.isfinite(samples["flux"]) & (samples["t1_us"] > 0) & (samples["t2e_us"] > 0)
    )
    if bad.any():
        raise ValueError(
            f"rows {samples.index[bad].tolist()} need a flux and positive t1_us and "
            "t2e_us; fill or drop them"
        )
    return (
        samples["flux"].to_numpy(np.float64),
        samples["t1_us"].to_numpy(np.float64),
        samples["t2e_us"].to_numpy(np.float64),
    )


def _given_errors(samples: pd.DataFrame, name: str) -> NDArray[np.float64] | None:
    return samples[name].to_numpy(np.float64) if name in samples else None


def _gamma_phi_error(
    T1s: NDArray[np.float64],
    T2s: NDArray[np.float64],
    T1errs: NDArray[np.float64] | None,
    T2errs: NDArray[np.float64] | None,
) -> NDArray[np.float64]:
    """Propagate the errors to 1/T2 - 1/(2 T1); None is left out, both None give NaN."""
    parts = []
    if T2errs is not None:
        parts.append(T2errs / T2s**2)
    if T1errs is not None:
        parts.append(0.5 * T1errs / T1s**2)
    return (
        np.sqrt(np.sum(np.square(parts), axis=0))
        if parts
        else np.full(len(T2s), np.nan)
    )


def probe_t2(
    samples: pd.DataFrame,
    params: Params,
    noise: Dephasing,
    *,
    resonator: Resonator | None = None,
    known: Mapping[str, float] | None = None,
    min_sensitivity: float = 1e-3,
) -> pd.DataFrame:
    """Explain dephasing with one mechanism: the value each sample alone would need.

    known holds the other mechanism at a value and subtracts its rate first. The
    table keeps the row labels and has flux, gamma_phi (what is left for noise)
    with gamma_phi_err, per_unit (the rate one unit of noise causes) and a column
    named noise. Rows that need no such noise, or whose per_unit is below
    min_sensitivity times the largest, are dropped; ValueError if none remain.
    Take .median() of an A_phi probe and .min() of an n_th probe as a fit start:
    away from half flux, flux noise passes for photons.
    """
    fluxs, T1s, T2s = _measured(samples)
    left = 1 / T2s - 1 / (2 * T1s)
    for _, rate in t2_rates(params, fluxs, known or {}, resonator).items():
        left = left - rate.to_numpy()
    unit = t2_rates(params, fluxs, {noise: 1.0}, resonator)[noise].to_numpy()
    sensitive = unit > min_sensitivity * unit.max()
    table = pd.DataFrame(
        {
            "flux": fluxs,
            "gamma_phi": left,
            "gamma_phi_err": _gamma_phi_error(
                T1s,
                T2s,
                _given_errors(samples, "t1_err_us"),
                _given_errors(samples, "t2e_err_us"),
            ),
            "per_unit": unit,
            noise: left / np.where(sensitive, unit, np.nan),
        },
        index=samples.index,
    )
    table = table.loc[table[noise] > 0]
    if table.empty:
        raise ValueError(f"no sample needs a positive {noise}")
    return table


def fit_t2(
    samples: pd.DataFrame,
    params: Params,
    init: Mapping[str, float],
    *,
    resonator: Resonator | None = None,
    t1_errors: MeasurementErrorPolicy | None = None,
    t2_errors: MeasurementErrorPolicy | None = None,
    **options: Unpack[FitOptions],
) -> NoiseFit:
    """Fit the dephasing 1/t2e_us - 1/(2 t1_us) that measured T1 leaves unexplained.

    init gives a start value for each mechanism to include: A_phi, and n_th with
    resonator. t1_errors and t2_errors decide how missing t1_err_us and t2e_err_us
    are filled, in us; a column that samples does not have is left out of the
    weights. options are the FitOptions: bounds, fixed, loss, weighting
    and max_nfev. The result table has gamma_phi and model in 1/us. Rows without a
    flux, T1 and T2, or with t2e_us at or above 2 t1_us, raise ValueError.
    """
    if not init:
        raise ValueError("init needs A_phi, n_th or both")
    fluxs, T1s, T2s = _measured(samples)
    gamma_phi = 1 / T2s - 1 / (2 * T1s)
    if (gamma_phi <= 0).any():
        raise ValueError(
            f"rows {samples.index[gamma_phi <= 0].tolist()} have t2e_us at or above "
            "2 t1_us, which leaves no dephasing to fit; drop them"
        )
    weights = build_flux_residual_weights(fluxs, options.get("weighting"))

    def errors(
        name: str, times: NDArray[np.float64], policy: MeasurementErrorPolicy | None
    ) -> NDArray[np.float64] | None:
        given = _given_errors(samples, name)
        if given is None:
            return None
        return resolve_measurement_errors(
            times, given, policy=policy, flux_weights=weights, name=name
        ).effective_errors

    sigma = _gamma_phi_error(
        T1s,
        T2s,
        errors("t1_err_us", T1s, t1_errors),
        errors("t2e_err_us", T2s, t2_errors),
    )
    # Rows without any error estimate weigh as an error of 1 per us.
    sigma = np.where(np.isnan(sigma), 1.0, sigma)
    # Rates are proportional to their values, so one evaluation serves every step.
    unit = t2_rates(params, fluxs, dict.fromkeys(init, 1.0), resonator)

    def model(values: Mapping[str, float]) -> NDArray[np.float64]:
        rates = unit.mul(pd.Series(values))
        return rates.sum(axis=1, skipna=False).to_numpy(np.float64)

    return fit_noise(
        model,
        lambda gamma: (gamma - gamma_phi) / sigma,
        samples.loc[:, ["flux"]].assign(gamma_phi=gamma_phi),
        init,
        **options,
    )


def t2_curves(
    params: Params,
    values: Mapping[str, float],
    fluxs: NDArray[np.float64],
    t1_us: NDArray[np.float64],
    *,
    resonator: Resonator | None = None,
) -> pd.DataFrame:
    """Return the limits on T2 in us: one row per flux.

    t1_us is T1 on the same fluxs: t1_curves(...)["t1_us"], or np.interp of the
    samples. values holds the mechanisms to include, such as NoiseFit.values.
    Columns are flux, the total t2e_us, relaxation (2 T1) and one limit per
    mechanism, infinite where it causes no dephasing.
    """
    rates = t2_rates(params, fluxs, values, resonator)
    dephasing = rates.sum(axis=1, skipna=False).to_numpy()
    relaxation = 2 * np.asarray(t1_us, dtype=np.float64)
    curves = pd.DataFrame(
        {
            "flux": fluxs,
            "t2e_us": 1 / (1 / relaxation + dephasing),
            "relaxation": relaxation,
        }
    )
    with np.errstate(divide="ignore"):  # no flux noise at half flux
        for name, rate in rates.items():
            curves[name] = 1 / rate.to_numpy()
    return curves
