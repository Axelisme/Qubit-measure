"""The real-sample overlay draws the measured T1 nearest to the operating flux."""

import numpy as np
import pandas as pd
import pytest
from plotly.graph_objects import Figure, Scatter
from zcu_tools.notebook.analysis.design import add_real_sample
from zcu_tools.notebook.analysis.fit_tools import Resonator
from zcu_tools.simulate.fluxonium import calculate_eff_t1

PARAMS = (4.0, 1.0, 1.0)
RESONATOR: Resonator = {"bare_rf": 7.0, "g": 0.1, "kappa": 7e-3}
CHANNELS: list[tuple[str, dict[str, object]]] = [("t1_capacitive", {"Q_cap": 4e5})]


def _overlay(samples: pd.DataFrame) -> Figure:
    fig = Figure()
    add_real_sample(
        fig,
        samples,
        PARAMS,
        RESONATOR,
        name="Q4",
        noise_channels=CHANNELS,
        Temp=0.05,
        flux=0.5,
        max_photon=5,
    )
    return fig


def test_overlay_uses_the_nearest_row_that_has_a_t1() -> None:
    samples = pd.DataFrame(
        {
            "flux": [0.2, 0.48, 0.5, np.nan],
            "t1_us": [11.0, 22.0, np.nan, 44.0],
        }
    )

    heights: list[float] = []
    for trace in _overlay(samples).data:
        assert isinstance(trace, Scatter)
        heights.extend(np.asarray(trace.y, dtype=np.float64).tolist())

    predicted_us = 1e-3 * calculate_eff_t1(0.5, CHANNELS, 0.05, PARAMS)
    np.testing.assert_allclose(heights, [22.0, predicted_us], rtol=1e-6)


def test_overlay_without_a_usable_row_names_the_sample() -> None:
    samples = pd.DataFrame({"flux": [np.nan, 0.5], "t1_us": [11.0, np.nan]})
    with pytest.raises(ValueError, match="Q4"):
        _overlay(samples)
