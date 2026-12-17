"""Notebook search presents the shared numerical result only when requested."""

from pathlib import Path

import h5py
import numpy as np
import pytest
from zcu_tools.analysis.fluxdep.models import (
    TransitionDict,
    energy2transition,
    fit_model_energies,
)
from zcu_tools.analysis.fluxdep.search import (
    ParamBounds,
    SpectrumPoints,
    search_database,
)
from zcu_tools.notebook.analysis.fluxdep import search_in_database


def test_search_presented_as_native_diagnostic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    params = (3.6, 0.95, 0.57)
    intervals = tuple((p, p) for p in params)
    transitions: TransitionDict = {"transitions": [(0, 1)]}
    grid = np.linspace(0, 1, 201)
    energies = fit_model_energies(params, grid, [transitions])
    path = str(tmp_path / "model.h5")
    with h5py.File(path, "w") as file:
        file.create_dataset("fluxs", data=grid)
        file.create_dataset("params", data=[params])
        file.create_dataset("energies", data=[energies])
    lines, _ = energy2transition(energies, transitions)
    rows = np.arange(26, 41, 2)
    freqs = lines[rows, 0].copy()
    freqs[-1] += 1.0
    points = [SpectrumPoints(grid[rows], freqs, 0.01, (0.0, 10.0))]
    bounds = ParamBounds(*intervals)
    direct = search_database(points, path, transitions, bounds)
    shown = []
    # The public return value exposes the Figure, not the PNG sent to IPython.
    monkeypatch.setattr(
        "zcu_tools.notebook.analysis.fluxdep.fitting.display", shown.append
    )

    fitted, figure = search_in_database(
        points, path, transitions, bounds.EJ, bounds.EC, bounds.EL
    )

    assert fitted == direct.params
    (image,) = shown
    assert image.data.startswith(b"\x89PNG\r\n\x1a\n")
    assert figure.canvas.manager is None
    observed, *scoring = figure.axes
    assert observed.get_legend_handles_labels()[1] == [
        "Explained",
        "Unexplained",
        "Nearest prediction",
    ]
    assert all(ax.get_ylabel() == "Score (Φ₀)" for ax in scoring)
    assert all(ax.collections[0].get_rasterized() for ax in scoring)
    assert search_in_database(
        points, path, transitions, bounds.EJ, bounds.EC, bounds.EL, plot=False
    ) == (fitted, None)
    assert len(shown) == 1
