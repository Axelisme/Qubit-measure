"""Tests for the display name shared by the analysis apps."""

import pytest
from zcu_tools.gui.app.analysis_project import spectrum_display_name


@pytest.mark.parametrize(
    ("identity", "caption"),
    [
        ("/datasets/entry/run-42/data.h5", "run-42/data.h5"),
        ("/home/analyst/Downloads/qubit_flux.hdf5", "Downloads/qubit_flux.hdf5"),
        (r"C:\datasets\entry\run-42\data.h5", "run-42/data.h5"),
        (r"\\server\share\run-42\data.h5", "run-42/data.h5"),
        ("run-42", "run-42"),
    ],
)
def test_display_name(identity: str, caption: str) -> None:
    assert spectrum_display_name(identity) == caption
