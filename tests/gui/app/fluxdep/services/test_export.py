"""Tests for exporting and restoring spectra.

Retire the v2 alignment refusal test when checkpoints can preserve an unaligned
spectrum with points.
"""

from __future__ import annotations

import os
from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.analysis.fluxdep.io import load_spectrums
from zcu_tools.gui.app.analysis_project.native import NativeSpectrumSelection
from zcu_tools.gui.app.fluxdep.services.alignment import AlignmentService, PointsService
from zcu_tools.gui.app.fluxdep.services.export import ExportService
from zcu_tools.gui.app.fluxdep.services.load import LoadService
from zcu_tools.gui.app.fluxdep.state import FluxDepState, SpecType
from zcu_tools.gui.expected_error import FailedPreconditionError

from tests.gui.app.analysis_project._native import native_spectrum_file
from tests.gui.app.fluxdep._points import synthetic_pick_state


def test_export_empty_raises(tmp_path):
    st = FluxDepState()
    path = tmp_path / "empty.hdf5"
    with pytest.raises(FailedPreconditionError) as caught:
        ExportService(st).export_spectrums(filepath=str(path))
    assert caught.value.reason_code == "no_spectrums"
    assert not path.exists()
    assert st.version.snapshot() == {}


def test_v2_export_refuses_unaligned_spectrum_with_points(spectrum_hdf5, tmp_path):
    filepath, *_ = spectrum_hdf5
    state = FluxDepState()
    name = LoadService(state).load_spectrum(filepath, "OneTone", "bias")
    PointsService(state).set_points(
        name, np.array([0.0]), np.array([5.0]), synthetic_pick_state(state, name)
    )
    path = tmp_path / "checkpoint.h5"

    with pytest.raises(FailedPreconditionError) as caught:
        ExportService(state).export_spectrums(str(path))

    assert caught.value.reason_code == "spectrum_not_aligned"
    assert os.path.basename(name) in str(caught.value)
    assert not path.exists()


def test_export_accepts_unaligned_spectrum_with_empty_points(spectrum_hdf5, tmp_path):
    filepath, *_ = spectrum_hdf5
    state = FluxDepState()
    name = LoadService(state).load_spectrum(filepath, "OneTone", "bias")
    PointsService(state).set_points(
        name, np.empty(0), np.empty(0), synthetic_pick_state(state, name)
    )
    path = tmp_path / "checkpoint.h5"

    output = ExportService(state).export_spectrums(str(path))

    assert output == str(path)
    spectra = load_spectrums(output)
    assert set(spectra) == {os.path.basename(name)}
    assert spectra[os.path.basename(name)]["points"]["freqs"].size == 0


def test_export_roundtrips_via_load_spectrums(spectrum_hdf5, tmp_path):
    filepath, *_ = spectrum_hdf5
    st = FluxDepState()
    name = LoadService(st).load_spectrum(filepath, "OneTone", "bias")
    AlignmentService(st).set_alignment(name, flux_half=0.0, flux_int=1.0)
    PointsService(st).set_points(
        name, np.array([0.0, 2.0]), np.array([5.0, 5.5]), synthetic_pick_state(st, name)
    )

    out = str(tmp_path / "spectrums.hdf5")
    resolved = ExportService(st).export_spectrums(filepath=out)
    assert resolved == out
    assert os.path.exists(out)

    loaded = load_spectrums(out)
    assert list(loaded) == ["Q1_flux_1.hdf5"]
    result = loaded["Q1_flux_1.hdf5"]
    assert result["offset"] == 0.5
    assert result["period"] == 2.0
    assert result["device"] == "bias"
    assert result["unit"] == "native"
    # points round-trip
    np.testing.assert_allclose(result["points"]["freqs"], [5.0, 5.5])
    # spectrum signals round-trip (shape preserved)
    assert (
        result["spectrum"]["signals"].shape == st.spectrums[name].raw["signals"].shape
    )


def test_native_run_groups_survive_checkpoint_restore_and_reexport(tmp_path):
    state = FluxDepState()
    loader = LoadService(state)
    selection = NativeSpectrumSelection("signal", "bias")
    runs: tuple[tuple[str, SpecType], ...] = (
        ("run-A", "OneTone"),
        ("run-B", "TwoTone"),
    )
    for run, kind in runs:
        folder = tmp_path / run
        folder.mkdir()
        path = native_spectrum_file(folder / "data.h5", None)
        loader.load_spectrum(str(path), kind, "bias", selection=selection)

    output = ExportService(state).export_spectrums(str(tmp_path / "checkpoint.h5"))
    groups = load_spectrums(output)
    assert set(groups) == {"run-A", "run-B"}
    assert groups["run-A"].get("type") == "OneTone"
    assert groups["run-B"].get("type") == "TwoTone"

    restored = FluxDepState()
    identities = LoadService(restored).load_processed_spectrums(output)
    assert set(identities) == {"run-A", "run-B"}
    reexport = ExportService(restored).export_spectrums(str(tmp_path / "reexport.h5"))
    assert set(load_spectrums(reexport)) == {"run-A", "run-B"}


def test_export_rejects_each_colliding_group_before_writing(tmp_path):
    state = FluxDepState()
    loader = LoadService(state)
    selection = NativeSpectrumSelection("signal", "bias")
    identities = []
    for entry in ("entry-1", "entry-2"):
        for group in ("R38", "R42"):
            folder = tmp_path / entry / group
            folder.mkdir(parents=True)
            path = native_spectrum_file(folder / "data.h5", None)
            identities.append(
                loader.load_spectrum(str(path), "OneTone", "bias", selection=selection)
            )

    output = tmp_path / "conflict.h5"
    with pytest.raises(FailedPreconditionError) as caught:
        ExportService(state).export_spectrums(str(output))

    assert caught.value.reason_code == "checkpoint_name_conflict"
    message = str(caught.value)
    for group in ("R38", "R42"):
        assert repr(group) in message
    assert all(identity in message for identity in identities)
    assert not output.exists()


def test_export_rejects_data_h5_without_a_named_parent_before_writing(
    spectrum_hdf5, tmp_path
):
    filepath, *_ = spectrum_hdf5
    state = FluxDepState()
    identity = LoadService(state).load_spectrum(filepath, "OneTone", "bias")
    state.put_spectrum(replace(state.get_spectrum(identity), name="/data.h5"))
    output = tmp_path / "invalid.h5"

    with pytest.raises(FailedPreconditionError) as caught:
        ExportService(state).export_spectrums(str(output))

    assert caught.value.reason_code == "checkpoint_name_invalid"
    assert "/data.h5" in str(caught.value)
    assert not output.exists()
