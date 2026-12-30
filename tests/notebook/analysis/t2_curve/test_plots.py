"""T2 figures show the samples, the limits and the noise that explains them."""

from collections.abc import Iterator

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes
from numpy.typing import NDArray
from zcu_tools.notebook.analysis.fit_tools import Resonator
from zcu_tools.notebook.analysis.t2_curve import (
    plot_t2,
    plot_t2_photon_limit,
    plot_t2_probe,
    plot_t2_probe_flux,
    probe_t2,
)

SAMPLES = pd.DataFrame(
    {"flux": [0.5, 0.51, 0.52], "t1_us": [60.0, 70.0, 80.0], "t2e_us": [30.0, 8.0, 4.0]}
)
CURVES = pd.DataFrame(
    {
        "flux": [0.5, 0.51, 0.52],
        "t2e_us": [31.0, 8.0, 4.0],
        "relaxation": [120.0, 140.0, 160.0],
        "A_phi": [np.inf, 9.0, 4.5],
    }
)
PROBE = pd.DataFrame(
    {
        "flux": [0.51, 0.52],
        "gamma_phi": [0.1, 0.2],
        "gamma_phi_err": [0.01, np.nan],
        "per_unit": [5e4, 1e5],
        "A_phi": [2e-6, 2e-6],
    }
)


@pytest.fixture(autouse=True)
def close_figures() -> Iterator[None]:
    yield
    plt.close("all")


def points(ax: Axes, label: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    line = next(item for item in ax.lines if item.get_label() == label)
    x, y = line.get_data()
    return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)


def test_samples_are_drawn_with_twice_t1() -> None:
    _, ax = plot_t2(SAMPLES)
    np.testing.assert_allclose(points(ax, "2*T1")[1], [120.0, 140.0, 160.0])
    measured = np.asarray(ax.lines[0].get_xydata(), dtype=np.float64)
    np.testing.assert_allclose(measured, [[0.5, 30.0], [0.51, 8.0], [0.52, 4.0]])


def test_limits_keep_the_samples_in_view_when_one_diverges() -> None:
    _, ax = plot_t2(SAMPLES.assign(t2e_err_us=1.0), CURVES, text="A_phi = 2e-6")
    np.testing.assert_allclose(points(ax, "all combined")[1], CURVES["t2e_us"])
    np.testing.assert_allclose(points(ax, "2*T1 model")[1], CURVES["relaxation"])
    low, high = ax.get_ylim()
    assert low < 4.0 and 160.0 < high < 1000.0
    assert "photon shot noise" not in {line.get_label() for line in ax.lines}
    assert "A_phi = 2e-6" in {text.get_text() for text in ax.texts}


def test_probe_figures_draw_the_chosen_value() -> None:
    _, ax = plot_t2_probe(PROBE, "A_phi", 2e-6)
    x, y = points(ax, "A_phi = 2e-06")
    np.testing.assert_allclose(y, 2e-6 * x)
    _, ax = plot_t2_probe_flux(PROBE, "A_phi", 2e-6)
    np.testing.assert_allclose(
        points(ax, "each sample alone"), PROBE[["flux", "A_phi"]].T
    )
    np.testing.assert_allclose(points(ax, "A_phi = 2e-06")[1], 2e-6)


def test_photon_limit_marks_the_probed_photon_number() -> None:
    params = (4.0, 1.0, 0.9)
    resonator: Resonator = {"bare_rf": 6.0, "g": 0.08, "kappa": 0.005}
    needed = probe_t2(SAMPLES.iloc[:1], params, "n_th", resonator=resonator)
    _, ax = plot_t2_photon_limit(SAMPLES.iloc[0], params, resonator)
    n_th = float(needed["n_th"].iloc[0])
    np.testing.assert_allclose(points(ax, f"n_th = {n_th:.2e}")[0], n_th)
    x, y = points(ax, "2*T1 with thermal photons")
    np.testing.assert_allclose(np.interp(n_th, x, y), 30.0, rtol=1e-3)
