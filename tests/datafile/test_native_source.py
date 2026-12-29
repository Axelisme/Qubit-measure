"""The shared source reader keeps declared native content and metadata together."""

from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
from zcu_tools.datafile import (
    Container,
    ContainerAttrs,
    DataArray,
    FormatError,
    load,
    read_spectrum_source,
    save,
)
from zcu_tools.experiment.native_persistence import metadata_from_container

from tests.gui.app.analysis_project._native import native_spectrum_file


def test_named_spectrum_retains_real_coordinates_and_metadata(tmp_path: Path) -> None:
    path = tmp_path / "spectrum.h5"
    save(
        path,
        Container(
            vars={
                "Frequency": DataArray([4e9, 5e9], unit="Hz"),
                "Current": DataArray([-0.1, 0.2], unit="A"),
                "signals": DataArray(
                    np.eye(2, dtype=complex), dims=("Current", "Frequency"), unit="V"
                ),
                "note": DataArray("offline", dims=()),
            },
            docs={"metadata": {"experiment": "test/scan"}},
            groups={},
            attrs=ContainerAttrs("4.0", "test", "experiment-run", {}),
        ),
    )
    source = read_spectrum_source(str(path))
    assert isinstance(source, Container)
    assert source.vars["signals"].dims == ("Current", "Frequency")
    assert source.vars["note"].values.item() == "offline"
    assert source.vars["Current"].unit == "A"
    assert source.vars["Frequency"].unit == "Hz"
    np.testing.assert_array_equal(source.vars["Current"].values, [-0.1, 0.2])
    np.testing.assert_array_equal(source.vars["Frequency"].values, [4e9, 5e9])
    assert source.docs["metadata"]["experiment"] == "test/scan"


def test_spectrum_rejects_prior_native_header_before_decoding_signals(
    tmp_path: Path,
) -> None:
    path = tmp_path / "old.h5"
    with h5py.File(path, "w") as file:
        file.attrs.update(format="zcu.container", format_version="3.0", producer="test")
        for group in ("vars", "docs", "groups"):
            file.create_group(group)
    with pytest.raises(FormatError, match="expected major 4"):
        read_spectrum_source(str(path))


def test_native_read_keeps_acquisition_metadata(tmp_path):
    path = native_spectrum_file(tmp_path / "data.h5", {"coil": {"value": 0.2}})
    source = read_spectrum_source(str(path))
    assert isinstance(source, Container)
    assert metadata_from_container(source).device_snapshot == {"coil": {"value": 0.2}}


def test_declared_native_metadata_is_not_hidden_by_a_labber_fallback(tmp_path):
    path = native_spectrum_file(tmp_path / "invalid.h5", None)
    source = load(path)
    save(path, replace(source, docs={"metadata": {"run_id": "invalid"}}), replace=True)
    decoded = read_spectrum_source(str(path))
    assert isinstance(decoded, Container)
    with pytest.raises(ValueError, match="/docs/metadata"):
        metadata_from_container(decoded)
