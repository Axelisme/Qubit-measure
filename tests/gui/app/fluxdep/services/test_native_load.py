"""Native variable/axis/device selections enter through the app load service."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.analysis.fluxdep.io import load_spectrums
from zcu_tools.datafile import load, save
from zcu_tools.gui.app.analysis_project.native import NativeSpectrumSelection
from zcu_tools.gui.app.fluxdep.services.export import ExportService
from zcu_tools.gui.app.fluxdep.services.load import LoadService
from zcu_tools.gui.app.fluxdep.state import FluxDepState
from zcu_tools.gui.expected_error import InvalidInputError

from tests.gui.app.analysis_project._native import native_spectrum_file


def test_native_load_and_restore_keep_device_and_all_numeric_snapshot_values(tmp_path):
    path = native_spectrum_file(
        tmp_path / "data.h5",
        {
            "coil": {"value": 99.0, "value_unit": "mA"},
            "unscanned": {"value": 2},
            "rf": {"value": True},
            "switch": {"value": "on"},
        },
    )
    state = FluxDepState()
    name = LoadService(state).load_spectrum(
        str(path),
        "OneTone",
        " coil ",
        selection=NativeSpectrumSelection("signal", "bias"),
    )
    entry = state.get_spectrum(name)
    assert (entry.device, entry.unit) == ("coil", "A")
    assert entry.device_snapshot == {
        "coil": {"value": 99.0, "unit": "mA"},
        "unscanned": {"value": 2.0, "unit": "native"},
    }

    output = ExportService(state).export_spectrums(str(tmp_path / "processed.hdf5"))
    restored = FluxDepState()
    (restored_name,) = LoadService(restored).load_processed_spectrums(output)
    restored_entry = restored.get_spectrum(restored_name)
    assert (restored_entry.device, restored_entry.unit) == ("coil", "A")
    assert restored_entry.device_snapshot == entry.device_snapshot


@pytest.mark.parametrize("duplicate_source", ["same-path", "symlink"])
def test_load_keeps_distinct_native_runs_and_refuses_duplicate_identity(
    tmp_path, duplicate_source
):
    runs = [tmp_path / "run-1", tmp_path / "run-2"]
    for run in runs:
        run.mkdir()
    first, second = [native_spectrum_file(run / "data.h5", None) for run in runs]
    state = FluxDepState()
    service = LoadService(state)
    selection = NativeSpectrumSelection("signal", "bias")

    assert service.load_spectrum(
        str(first), "OneTone", "bias", selection=selection
    ) == str(first)
    assert service.load_spectrum(
        str(second), "TwoTone", "bias", selection=selection
    ) == str(second)
    assert list(state.spectrums) == [str(first), str(second)]
    first_entry = state.get_spectrum(str(first))
    second_entry = state.get_spectrum(str(second))
    versions = state.version.snapshot()

    # A removed source cannot be read; duplicate rejection must happen first.
    duplicate = first
    if duplicate_source == "symlink":
        duplicate = tmp_path / "alias.h5"
        duplicate.symlink_to(first)
    first.unlink()
    with pytest.raises(InvalidInputError) as caught:
        service.load_spectrum(str(duplicate), "OneTone", "bias", selection=selection)

    assert caught.value.reason_code == "spectrum_name_conflict"
    assert str(first) in str(caught.value)
    assert "Remove" in str(caught.value)
    assert list(state.spectrums) == [str(first), str(second)]
    assert state.get_spectrum(str(first)) is first_entry
    assert state.get_spectrum(str(second)) is second_entry
    assert state.version.snapshot() == versions


@pytest.mark.parametrize("snapshot", [None, {}])
def test_native_no_target_preserves_unrecorded_vs_empty_snapshot(tmp_path, snapshot):
    path = native_spectrum_file(tmp_path / "data.h5", snapshot)
    state = FluxDepState()
    name = LoadService(state).load_spectrum(
        str(path),
        "OneTone",
        "bias",
        selection=NativeSpectrumSelection("signal", "bias"),
    )
    entry = state.get_spectrum(name)
    assert entry.device == "bias"
    assert entry.unit == "A"
    assert entry.device_snapshot == snapshot
    np.testing.assert_allclose(entry.raw["freqs"], [4, 5, 6])
    np.testing.assert_array_equal(entry.raw["signals"], [[1j, 2j, 3j], [4j, 5j, 6j]])
    output = ExportService(state).export_spectrums(str(tmp_path / "processed.hdf5"))
    restored = load_spectrums(output)[tmp_path.name]
    assert ("device_snapshot" in restored) == (snapshot is not None)


@pytest.mark.parametrize(
    "snapshot", [None, {}, {"coil": {"value": 0.002, "value_unit": "A"}}]
)
def test_load_projects_only_device_snapshot_without_run_provenance(tmp_path, snapshot):
    path = native_spectrum_file(tmp_path / "minimal.h5", None)
    source = load(path)
    metadata = {} if snapshot is None else {"device_snapshot": snapshot}
    save(path, replace(source, docs={"metadata": metadata}), replace=True)
    state = FluxDepState()
    name = LoadService(state).load_spectrum(
        str(path),
        "OneTone",
        "bias",
        selection=NativeSpectrumSelection("signal", "bias"),
    )
    expected = None if snapshot is None else {}
    if snapshot:
        expected = {"coil": {"value": 0.002, "unit": "A"}}
    assert state.get_spectrum(name).device_snapshot == expected


@pytest.mark.parametrize("metadata", [None, {"device_snapshot": []}])
def test_missing_metadata_is_unrecorded_but_invalid_metadata_refuses_publication(
    tmp_path, metadata
):
    path = native_spectrum_file(tmp_path / "data.h5", None)
    source = load(path)
    save(
        path,
        replace(source, docs={} if metadata is None else {"metadata": metadata}),
        replace=True,
    )
    state = FluxDepState()
    service = LoadService(state)
    if metadata is None:
        name = service.load_spectrum(
            str(path),
            "OneTone",
            "bias",
            selection=NativeSpectrumSelection("signal", "bias"),
        )
        assert state.get_spectrum(name).device_snapshot is None
    else:
        with pytest.raises(ValueError, match="/docs/metadata"):
            service.load_spectrum(
                str(path),
                "OneTone",
                "bias",
                selection=NativeSpectrumSelection("signal", "bias"),
            )
        assert state.spectrums == {}
