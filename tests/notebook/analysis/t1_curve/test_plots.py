"""T1 figures show the samples, the model and where a single T1 is ambiguous."""

from collections.abc import Iterator

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from numpy.typing import NDArray
from zcu_tools.notebook.analysis.t1_curve import (
    parameter_text,
    plot_probe,
    plot_probe_dipole,
    plot_t1,
)

SAMPLES = pd.DataFrame({"flux": [0.5, 0.6, 0.7], "t1_us": [8.0, 10.0, 9.0]})
CURVES = pd.DataFrame(
    {
        "flux": [0.5, 0.55, 0.65, 0.7],
        "t1_us": [7.0, 8.0, 7.5, 7.0],
        "secondary_fraction": [0.0, 0.1, 0.2, -0.3],
        "Q_cap": [20.0, 21.0, 22.0, 23.0],
        "Purcell": [1000.0, 1100.0, 1200.0, 1300.0],
    }
)
PROBE = pd.DataFrame(
    {
        "omega": [1.0, 2.0, 4.0],
        "t1_us": [8.0, 10.0, 9.0],
        "t1_err_us": [0.5, np.nan, 0.5],
        "dipole": [3e-9, 1e-9, 2e-9],
        "Q": [1e5, 1e5, 1e5],
        "Q_err": [1e3, np.nan, 1e3],
    }
)


@pytest.fixture(autouse=True)
def close_figures() -> Iterator[None]:
    yield
    plt.close("all")


def line(ax: Axes, label: str) -> Line2D:
    return next(item for item in ax.lines if item.get_label() == label)


def points(item: Line2D) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    x, y = item.get_data()
    return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)


def test_samples_alone_are_drawn_against_flux() -> None:
    _, ax = plot_t1(SAMPLES)
    np.testing.assert_allclose(points(ax.lines[0])[0], SAMPLES["flux"])
    np.testing.assert_allclose(points(ax.lines[0])[1], 1e3 * SAMPLES["t1_us"])


def test_model_keeps_the_samples_in_view_and_circles_ambiguous_points() -> None:
    band = (CURVES.assign(t1_us=6.0), CURVES.assign(t1_us=9.0))
    _, ax = plot_t1(SAMPLES, CURVES, band=band, text="Temp = 60 mK")
    np.testing.assert_allclose(
        points(line(ax, "effective T1"))[1], 1e3 * CURVES["t1_us"]
    )
    np.testing.assert_allclose(points(line(ax, "Q_cap"))[1], 1e3 * CURVES["Q_cap"])
    assert ax.get_ylim()[1] < 1e3 * CURVES["Purcell"].min()
    circled = line(ax, "non-single-exponential model")
    np.testing.assert_allclose(points(circled)[0], [0.65])
    assert len(ax.collections) == 2  # sample error bars and the band
    assert "Temp = 60 mK" in {text.get_text() for text in ax.texts}


def test_no_circles_without_ambiguous_points() -> None:
    _, ax = plot_t1(SAMPLES, CURVES.assign(secondary_fraction=0.1))
    assert "non-single-exponential model" not in {item.get_label() for item in ax.lines}


@pytest.mark.parametrize(("noise", "label"), [("Q_cap", "Q_cap"), ("x_qp", "1/x_qp")])
def test_probe_figures_name_the_mechanism(noise: str, label: str) -> None:
    _, ax = plot_probe(PROBE, noise)
    assert ax.get_ylabel() == label
    np.testing.assert_allclose(points(ax.lines[-1])[1], [1e5, 1e5])
    _, ax = plot_probe_dipole(PROBE, noise)
    np.testing.assert_allclose(points(ax.lines[0])[0], sorted(PROBE["dipole"]))
    assert all(noise in text.get_text() for text in ax.texts)


def test_parameter_text_shows_temperature_in_mk() -> None:
    assert parameter_text({"Q_cap": 4e5, "Temp": 0.06}) == (
        "Q_cap = 4.000e+05\nTemp = 60.00 mK"
    )
