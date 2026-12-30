"""Echo T2 probes, fit and limits on a plain samples table."""

import numpy as np
import pandas as pd
import pytest
from zcu_tools.notebook.analysis.fit_tools import (
    FluxResidualWeighting,
    MeasurementErrorPolicy,
    Resonator,
    predict_domega_dflux,
)
from zcu_tools.notebook.analysis.t2_curve import (
    Dephasing,
    fit_t2,
    pair_t1_t2,
    probe_t2,
    t2_curves,
    t2_rates,
)
from zcu_tools.simulate.fluxonium import calculate_dispersive_vs_flux_fast

PARAMS = (4.0, 1.0, 0.9)
FLUXS = np.linspace(0.492, 0.528, 9)
RESONATOR: Resonator = {"bare_rf": 6.0, "g": 0.08, "kappa": 0.005}
TRUTH = {"A_phi": 3e-6, "n_th": 4e-3}


def make_samples(values: dict[str, float]) -> pd.DataFrame:
    t1 = np.linspace(50.0, 70.0, FLUXS.size)
    rate = t2_rates(PARAMS, FLUXS, values, RESONATOR).sum(axis=1).to_numpy()
    labels = [f"run{i}" for i in range(FLUXS.size)]
    return pd.DataFrame(
        {"flux": FLUXS, "t1_us": t1, "t2e_us": 1 / (1 / (2 * t1) + rate)}, index=labels
    )


def test_pairing_keeps_every_round_and_joins_single_runs_with_their_own_errors() -> (
    None
):
    nan = np.nan
    samples = pd.DataFrame(
        [
            (0.52, 50.0, 2.0, 25.0, 1.0),  # two workflow rounds at one flux
            (0.52, 50.0, 2.0, 30.0, 1.0),
            (0.50, 20.0, nan, nan, nan),  # single Runs: T1 twice, then T2
            (0.50, 40.0, 4.0, nan, nan),
            (0.50002, nan, nan, 15.0, 0.5),
            (0.51, nan, nan, 10.0, 0.5),  # T2 without T1
            (nan, 30.0, 1.0, 10.0, 0.5),  # not calibrated
        ],
        columns=["flux", "t1_us", "t1_err_us", "t2e_us", "t2e_err_us"],
    ).assign(run_id="run")

    pairs = pair_t1_t2(samples)

    expected = pd.DataFrame(
        [
            (0.50002, 20.0, nan, 15.0, 0.5),
            (0.51, nan, nan, 10.0, 0.5),
            (0.52, 50.0, 2.0, 25.0, 1.0),
            (0.52, 50.0, 2.0, 30.0, 1.0),
        ],
        columns=["flux", "t1_us", "t1_err_us", "t2e_us", "t2e_err_us"],
    )
    pd.testing.assert_frame_equal(pairs, expected)
    without_errors = pair_t1_t2(samples.drop(columns=["t1_err_us", "t2e_err_us"]))
    assert without_errors["t2e_us"].tolist() == [15.0, 10.0, 25.0, 30.0]
    assert np.isnan(without_errors["t1_err_us"].to_numpy()).all()


def test_rates_follow_the_published_formulas() -> None:
    rates = t2_rates(PARAMS, FLUXS, TRUTH, RESONATOR)
    slope = np.abs(predict_domega_dflux(PARAMS, FLUXS))
    np.testing.assert_allclose(rates["A_phi"], np.sqrt(np.log(2)) * 3e-6 * slope)
    ground, excited = calculate_dispersive_vs_flux_fast(
        PARAMS, FLUXS, 6.0, 0.08, res_dim=5
    )
    chi, kappa = 2e3 * np.pi * (excited - ground), 2e3 * np.pi * 0.005
    np.testing.assert_allclose(
        rates["n_th"], 4e-3 * kappa * chi**2 / (kappa**2 + chi**2)
    )


def test_rates_need_a_resonator_for_photons_and_known_names() -> None:
    assert list(t2_rates(PARAMS, FLUXS, {"A_phi": 3e-6})) == ["A_phi"]
    with pytest.raises(ValueError, match="n_th needs resonator"):
        t2_rates(PARAMS, FLUXS, {"n_th": 1e-3})
    with pytest.raises(ValueError, match="Aphi"):
        t2_rates(PARAMS, FLUXS, {"Aphi": 3e-6})


@pytest.mark.parametrize(
    ("noise", "known"), [("A_phi", {"n_th": 4e-3}), ("n_th", {"A_phi": 3e-6})]
)
def test_probe_recovers_one_mechanism_next_to_a_known_one(
    noise: Dephasing, known: dict[str, float]
) -> None:
    table = probe_t2(
        make_samples(TRUTH), PARAMS, noise, resonator=RESONATOR, known=known
    )
    np.testing.assert_allclose(table[noise], TRUTH[noise], rtol=1e-9)
    np.testing.assert_allclose(table["gamma_phi"], table["per_unit"] * TRUTH[noise])


def test_probe_drops_samples_that_cannot_show_the_noise() -> None:
    samples = make_samples({"A_phi": 3e-6})
    samples.loc["run0", "t2e_us"] = 2.1 * samples.loc["run0", "t1_us"]
    slope = np.abs(predict_domega_dflux(PARAMS, FLUXS))
    table = probe_t2(samples, PARAMS, "A_phi", min_sensitivity=0.3)
    kept = (slope > 0.3 * slope.max()) & (np.arange(FLUXS.size) > 0)
    assert 0 < kept.sum() < FLUXS.size - 1
    assert list(table.index) == list(samples.index[kept])
    with pytest.raises(ValueError, match="no sample needs a positive A_phi"):
        probe_t2(samples.iloc[:1], PARAMS, "A_phi")


def test_probe_propagates_both_measured_errors() -> None:
    samples = make_samples(TRUTH).assign(t1_err_us=3.0, t2e_err_us=0.5)
    table = probe_t2(samples, PARAMS, "A_phi")
    expected = np.hypot(0.5 / samples["t2e_us"] ** 2, 1.5 / samples["t1_us"] ** 2)
    np.testing.assert_allclose(table["gamma_phi_err"], expected[table.index])


def test_fit_recovers_flux_and_photon_noise_together() -> None:
    samples = make_samples(TRUTH)
    fit = fit_t2(samples, PARAMS, {"A_phi": 1e-6, "n_th": 1e-3}, resonator=RESONATOR)
    assert fit.success
    assert fit.values == pytest.approx(TRUTH, rel=1e-4)
    gamma = 1 / samples["t2e_us"] - 1 / (2 * samples["t1_us"])
    np.testing.assert_allclose(fit.table["gamma_phi"], gamma)
    np.testing.assert_allclose(fit.table["model"], gamma, rtol=1e-4)


def test_fit_weighs_rows_by_propagated_error_and_crowding() -> None:
    samples = make_samples({"A_phi": 3e-6})
    samples["t2e_us"] *= np.linspace(0.8, 1.1, FLUXS.size)
    samples = samples.assign(t1_err_us=2.0, t2e_err_us=np.nan)
    fit = fit_t2(
        samples,
        PARAMS,
        {"A_phi": 1e-6},
        t2_errors=MeasurementErrorPolicy(
            nan_policy="bin_median", relative_floor=0.05, fallback_error=1.0
        ),
        weighting=FluxResidualWeighting(mode="equal_flux_bin", bin_count=2),
    )
    gamma = 1 / samples["t2e_us"] - 1 / (2 * samples["t1_us"])
    t2_error = np.maximum(1.0, 0.05 * samples["t2e_us"])
    sigma = np.hypot(t2_error / samples["t2e_us"] ** 2, 1.0 / samples["t1_us"] ** 2)
    crowd = np.where(0.5 * (FLUXS[0] + FLUXS[-1]) > FLUXS, 4, 5)
    weight = 1 / (crowd * sigma**2)
    unit = t2_rates(PARAMS, FLUXS, {"A_phi": 1.0})["A_phi"].to_numpy()
    expected = np.sum(weight * unit * gamma) / np.sum(weight * unit**2)
    assert fit.values["A_phi"] == pytest.approx(expected, rel=1e-6)


def test_a_missing_error_column_leaves_the_other_error_in_charge() -> None:
    samples = make_samples({"A_phi": 3e-6})
    samples["t2e_us"] *= np.linspace(0.8, 1.1, FLUXS.size)
    samples["t2e_err_us"] = np.linspace(0.1, 2.0, FLUXS.size)

    fit = fit_t2(samples, PARAMS, {"A_phi": 1e-6})
    table = probe_t2(samples, PARAMS, "A_phi")

    gamma = 1 / samples["t2e_us"] - 1 / (2 * samples["t1_us"])
    sigma = samples["t2e_err_us"] / samples["t2e_us"] ** 2
    unit = t2_rates(PARAMS, FLUXS, {"A_phi": 1.0})["A_phi"].to_numpy()
    expected = np.sum(unit * gamma / sigma**2) / np.sum((unit / sigma) ** 2)
    assert fit.values["A_phi"] == pytest.approx(expected, rel=1e-6)
    np.testing.assert_allclose(table["gamma_phi_err"], sigma[table.index])


@pytest.mark.parametrize("column", ["flux", "t1_us", "t2e_us"])
def test_rows_without_a_measurement_are_named(column: str) -> None:
    samples = make_samples(TRUTH)
    samples.loc["run3", column] = np.nan
    with pytest.raises(ValueError, match=r"rows \['run3'\] need"):
        fit_t2(samples, PARAMS, {"A_phi": 1e-6})
    with pytest.raises(ValueError, match=r"rows \['run3'\] need"):
        probe_t2(samples, PARAMS, "A_phi")


def test_fit_names_rows_above_twice_t1_and_needs_a_mechanism() -> None:
    samples = make_samples(TRUTH)
    samples.loc["run2", "t2e_us"] = 2 * samples.loc["run2", "t1_us"]
    with pytest.raises(ValueError, match=r"rows \['run2'\] have t2e_us"):
        fit_t2(samples, PARAMS, {"A_phi": 1e-6})
    with pytest.raises(ValueError, match="init needs"):
        fit_t2(samples, PARAMS, {})


def test_a_nan_value_does_not_vanish_from_the_total() -> None:
    curves = t2_curves(PARAMS, {"A_phi": np.nan}, FLUXS, np.full(FLUXS.size, 50.0))
    assert np.isnan(curves["t2e_us"].to_numpy()).all()


def test_curves_add_the_limits_as_rates() -> None:
    fluxs = np.array([0.5, 0.51])
    t1 = np.array([50.0, 60.0])
    curves = t2_curves(PARAMS, TRUTH, fluxs, t1, resonator=RESONATOR)
    rates = t2_rates(PARAMS, fluxs, TRUTH, RESONATOR)
    np.testing.assert_allclose(curves["relaxation"], 2 * t1)
    np.testing.assert_allclose(curves["n_th"], 1 / rates["n_th"])
    np.testing.assert_allclose(curves["A_phi"].iloc[1], 1 / rates["A_phi"].iloc[1])
    np.testing.assert_allclose(
        1 / curves["t2e_us"], 1 / (2 * t1) + rates["A_phi"] + rates["n_th"]
    )
    assert "n_th" not in t2_curves(PARAMS, {"A_phi": 3e-6}, fluxs, t1)
