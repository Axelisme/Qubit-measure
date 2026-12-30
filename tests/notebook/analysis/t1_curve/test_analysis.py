"""T1 probes, fits and curves on a plain samples table."""

import json

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from zcu_tools.notebook.analysis.fit_tools import (
    FluxResidualWeighting,
    MeasurementErrorPolicy,
    Resonator,
    predict_f01_mhz,
)
from zcu_tools.notebook.analysis.t1_curve import (
    Noise,
    fit_t1,
    probe_t1,
    purcell_t1_ns,
    purcell_Temp_limit,
    search_probe_Temp,
    spread,
    t1_curves,
)
from zcu_tools.notebook.analysis.t1_curve.forward import predict_manifold_t1
from zcu_tools.simulate.fluxonium import calculate_eff_t1_vs_flux_fast

PARAMS = (4.0, 1.0, 0.9)
FLUXS = np.linspace(0.505, 0.93, 8)
RESONATOR: Resonator = {"bare_rf": 6.0, "g": 0.08, "kappa": 0.005}
CHANNELS: dict[Noise, str] = {
    "Q_cap": "t1_capacitive",
    "x_qp": "t1_quasiparticle_tunneling",
    "Q_ind": "t1_inductive",
}


def make_samples(t1_ns: NDArray[np.float64]) -> pd.DataFrame:
    labels = [f"run{i}" for i in range(FLUXS.size)]
    return pd.DataFrame({"flux": FLUXS, "t1_us": 1e-3 * t1_ns}, index=labels)


def manifold_t1_ns(
    Temp: float | NDArray[np.float64], **values: float
) -> NDArray[np.float64]:
    names = {str(name): channel for name, channel in CHANNELS.items()}
    channels = [(names[name], {name: value}) for name, value in values.items()]
    return predict_manifold_t1(PARAMS, FLUXS, channels, Temp).T1_ns


@pytest.mark.parametrize(
    ("noise", "value"), [("Q_cap", 4e5), ("x_qp", 3e-6), ("Q_ind", 6e6)]
)
@pytest.mark.parametrize("with_purcell", [False, True])
def test_probe_recovers_the_loss_behind_every_point(
    noise: Noise, value: float, with_purcell: bool
) -> None:
    t1 = calculate_eff_t1_vs_flux_fast(
        PARAMS, FLUXS, [(CHANNELS[noise], {noise: value})], 0.06
    )
    if with_purcell:
        t1 = 1 / (1 / t1 + 1 / purcell_t1_ns(PARAMS, FLUXS, RESONATOR, 0.06))
    table = probe_t1(
        make_samples(t1),
        PARAMS,
        noise,
        Temp=0.06,
        purcell=RESONATOR if with_purcell else None,
    )
    assert list(table.index) == [f"run{i}" for i in range(FLUXS.size)]
    np.testing.assert_allclose(spread(table, noise), [value] * 3, rtol=1e-3)


def test_probe_searches_the_temperature_that_spreads_q_least() -> None:
    t1 = calculate_eff_t1_vs_flux_fast(
        PARAMS, FLUXS, [("t1_capacitive", {"Q_cap": 4e5})], 0.08
    )
    Temp = search_probe_Temp(make_samples(t1), PARAMS, "Q_cap", (0.03, 0.12))
    assert Temp == pytest.approx(0.08, rel=0.02)
    with pytest.raises(ValueError, match="no positive Q_cap points"):
        search_probe_Temp(
            make_samples(t1), PARAMS, "Q_cap", (0.03, 0.12), omega_range=(1e3, None)
        )


def test_probe_uses_measured_frequency_and_drops_unusable_points() -> None:
    limit = purcell_t1_ns(PARAMS, FLUXS, RESONATOR, 0.06)
    # The last point already sits above its Purcell limit, so no loss remains.
    samples = make_samples(np.r_[0.5 * limit[:-1], 2 * limit[-1]])
    measured = np.full(FLUXS.size, np.nan)
    measured[0] = 1000.0
    table = probe_t1(
        samples.assign(freq_mhz=measured),
        PARAMS,
        "Q_cap",
        Temp=0.06,
        purcell=RESONATOR,
        omega_range=(None, 20.0),
    )
    expected = 2e-3 * np.pi * np.r_[1000.0, predict_f01_mhz(PARAMS, FLUXS)[1:]]
    kept = (expected <= 20.0) & (np.arange(FLUXS.size) < FLUXS.size - 1)
    assert 0 < kept.sum() < FLUXS.size - 1
    np.testing.assert_allclose(table["omega"], expected[kept])
    with pytest.raises(ValueError, match="no positive Q_cap points"):
        probe_t1(samples, PARAMS, "Q_cap", Temp=0.06, omega_range=(1e3, None))


def test_spread_is_two_log_normal_sigmas_and_inverts_x_qp() -> None:
    table = pd.DataFrame({"Q": np.exp([1.0, 3.0])})
    np.testing.assert_allclose(spread(table, "Q_ind"), np.exp([0.0, 2.0, 4.0]))
    np.testing.assert_allclose(spread(table, "x_qp"), np.exp([-4.0, -2.0, 0.0]))


def test_fit_recovers_two_mechanisms_next_to_purcell() -> None:
    t1 = manifold_t1_ns(0.06, Q_cap=4e5, Q_ind=6e6)
    t1 = 1 / (1 / t1 + 1 / purcell_t1_ns(PARAMS, FLUXS, RESONATOR, 0.06))
    samples = make_samples(t1).assign(t1_err_us=5e-5 * t1)
    samples.loc["run3", "t1_err_us"] = np.nan
    fit = fit_t1(
        samples,
        PARAMS,
        {"Q_cap": 1e6, "Q_ind": 1e7, "Temp": 0.05},
        purcell=RESONATOR,
        errors=MeasurementErrorPolicy(nan_policy="bin_median"),
        weighting=FluxResidualWeighting(mode="equal_flux_bin", bin_count=4),
    )
    assert fit.success
    assert fit.values["Q_cap"] == pytest.approx(4e5, rel=1e-3)
    assert fit.values["Q_ind"] == pytest.approx(6e6, rel=1e-3)
    assert fit.values["Temp"] == pytest.approx(0.06, rel=1e-3)
    pd.testing.assert_frame_equal(fit.table[["flux", "t1_us"]], samples.iloc[:, :2])
    np.testing.assert_allclose(fit.table["model"], samples["t1_us"], rtol=1e-3)
    json.dumps({"params": fit.values, "stderr": fit.stderr, "fixed": fit.fixed})


def test_fit_takes_one_known_temperature_per_sample() -> None:
    Temps = np.linspace(0.04, 0.09, FLUXS.size)
    samples = make_samples(manifold_t1_ns(Temps, Q_cap=4e5))
    init = {"Q_cap": 1e6, "Temp": Temps}
    fit = fit_t1(samples, PARAMS, init)
    assert fit.values["Q_cap"] == pytest.approx(4e5, rel=1e-4)
    assert set(fit.values) == {"Q_cap"}
    with pytest.raises(ValueError, match="Temp needs one value per row"):
        fit_t1(samples.iloc[1:], PARAMS, init)
    with pytest.raises(ValueError, match="purcell needs its own Temp"):
        fit_t1(samples, PARAMS, init, purcell=RESONATOR)
    held: Resonator = {**RESONATOR, "Temp": 0.05}
    assert fit_t1(samples, PARAMS, init, purcell=held).values["Q_cap"] > 4e5


@pytest.mark.parametrize(
    ("column", "value"), [("flux", np.nan), ("t1_us", np.nan), ("t1_us", 0.0)]
)
def test_unusable_rows_are_named_before_fitting(column: str, value: float) -> None:
    samples = make_samples(np.full(FLUXS.size, 5e4))
    samples.loc["run3", column] = value
    with pytest.raises(ValueError, match=r"rows \['run3'\]"):
        fit_t1(samples, PARAMS, {"Q_cap": 1e6, "Temp": 0.05})


@pytest.mark.parametrize("init", [{"Temp": 0.05}, {"Qcap": 1e6, "Temp": 0.05}])
def test_fit_needs_a_known_mechanism(init: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="at least one of"):
        fit_t1(make_samples(np.full(FLUXS.size, 5e4)), PARAMS, init)


def test_curves_combine_mechanisms_and_purcell() -> None:
    values = {"Q_cap": 4e5, "Q_ind": 6e6, "Temp": 0.06}
    curves = t1_curves(PARAMS, values, FLUXS, purcell=RESONATOR)
    limit = purcell_t1_ns(PARAMS, FLUXS, RESONATOR, 0.06)
    combined = manifold_t1_ns(0.06, Q_cap=4e5, Q_ind=6e6)
    np.testing.assert_allclose(curves["Q_cap"], 1e-3 * manifold_t1_ns(0.06, Q_cap=4e5))
    np.testing.assert_allclose(curves["Purcell"], 1e-3 * limit)
    np.testing.assert_allclose(curves["t1_us"], 1e-3 / (1 / combined + 1 / limit))
    assert "x_qp" not in curves


def test_purcell_uses_its_own_temperature_when_given() -> None:
    held: Resonator = {**RESONATOR, "Temp": 0.1}
    np.testing.assert_array_equal(
        purcell_t1_ns(PARAMS, FLUXS, held, 0.03),
        purcell_t1_ns(PARAMS, FLUXS, RESONATOR, 0.1),
    )


def test_purcell_temperature_limit_brackets_the_samples() -> None:
    samples = make_samples(purcell_t1_ns(PARAMS, FLUXS, RESONATOR, 0.08))

    def limit(scale: float) -> float:
        scaled = samples.assign(t1_us=scale * samples["t1_us"])
        return purcell_Temp_limit(scaled, PARAMS, RESONATOR, Temp_range=(0.02, 0.15))

    assert limit(1.0) == pytest.approx(0.08, rel=0.01)
    assert limit(1e-6) == 0.15
    with pytest.raises(ValueError, match="already below"):
        limit(1e6)
