"""Tests for LoadService — load an hdf5 spectrum into FluxDepState."""

from __future__ import annotations

from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest
from zcu_tools.datafile import LabberData
from zcu_tools.gui.app.analysis_project.native import NativeSpectrumSelection
from zcu_tools.gui.app.fluxdep.services.load import LoadService
from zcu_tools.gui.app.fluxdep.state import (
    AlignmentPublication,
    FluxDepState,
    spectrum_version_key,
)
from zcu_tools.gui.expected_error import (
    ExpectedError,
    FailedPreconditionError,
    InvalidInputError,
)


def test_load_spectrum_populates_state(spectrum_hdf5):
    filepath, dev_values, freqs_ghz, _signals = spectrum_hdf5
    st = FluxDepState()
    svc = LoadService(st)

    name = svc.load_spectrum(filepath, "OneTone", " coil ")

    assert name == str(Path(filepath).resolve())
    assert name in st.spectrums
    entry = st.spectrums[name]
    assert entry.spec_type == "OneTone"
    assert entry.device == "coil"
    # device values + freqs round-trip (freqs come back in GHz, already increasing)
    np.testing.assert_allclose(entry.raw["dev_values"], dev_values)
    np.testing.assert_allclose(entry.raw["freqs"], freqs_ghz)
    assert entry.raw["signals"].shape == (len(dev_values), len(freqs_ghz))
    # newly loaded: not aligned, no points yet
    assert entry.aligned is False
    assert entry.points_completed is False
    assert entry.points["freqs"].size == 0
    # version keys bumped (per-spectrum + set)
    assert st.version.get(spectrum_version_key(name)) == 1


@pytest.mark.parametrize("layout", ["native", "labber", "swapped-labber"])
def test_load_keeps_only_measured_traces(write_spectrum, layout):
    signals = np.array(
        [[1j, 2j], [np.nan, np.nan], [3j, 4j], [5j, np.nan], [np.nan, np.nan]]
    )
    path = write_spectrum("early-stop", signals, layout)
    state = FluxDepState()

    name = LoadService(state).load_spectrum(
        str(path),
        "TwoTone",
        "bias",
        selection=NativeSpectrumSelection("signal", "bias")
        if layout == "native"
        else None,
        transpose_axes=layout == "swapped-labber",
    )

    raw = state.get_spectrum(name).raw
    np.testing.assert_array_equal(raw["dev_values"], [0.0, 2.0])
    np.testing.assert_array_equal(raw["fluxs"], [0.5, 2.5])
    np.testing.assert_array_equal(raw["freqs"], [4.0, 5.0])
    np.testing.assert_array_equal(raw["signals"], [[1j, 2j], [3j, 4j]])


@pytest.mark.parametrize("layout", ["native", "labber"])
@pytest.mark.parametrize(
    ("signals", "message"),
    [
        ([[np.nan, np.nan], [np.nan, np.nan]], "No traces remain"),
        ([[1j, 2j], [np.nan, np.nan]], "At least two traces"),
        ([[1j, 2j], [3j, -np.inf]], "infinite"),
    ],
    ids=["all-nan", "one-trace", "infinity"],
)
def test_load_rejects_unusable_traces_without_publishing(
    write_spectrum, layout, signals, message
):
    path = write_spectrum("unusable", np.array(signals, dtype=np.complex128), layout)
    state = FluxDepState()

    with pytest.raises(InvalidInputError, match=message):
        LoadService(state).load_spectrum(
            str(path),
            "TwoTone",
            "bias",
            selection=NativeSpectrumSelection("signal", "bias")
            if layout == "native"
            else None,
        )
    assert state.spectrums == {}


def test_blank_device_cannot_publish_a_spectrum(spectrum_hdf5):
    filepath, *_ = spectrum_hdf5
    state = FluxDepState()
    with pytest.raises(InvalidInputError, match="device name"):
        LoadService(state).load_spectrum(filepath, "OneTone", " \t ")
    assert state.spectrums == {}


def test_load_spectrum_default_alignment_identity(spectrum_hdf5):
    filepath, dev_values, _, _ = spectrum_hdf5
    st = FluxDepState()
    name = LoadService(st).load_spectrum(filepath, "OneTone", "bias")
    entry = st.spectrums[name]
    # identity default: flux_half=0, period=1 → fluxs = dev_values + 0.5
    assert (entry.flux_half, entry.flux_int, entry.flux_period) == (0.0, 0.0, 1.0)
    np.testing.assert_allclose(entry.raw["fluxs"], dev_values + 0.5)


@pytest.fixture
def another_spectrum(spectrum_hdf5, tmp_path):
    filepath, *_ = spectrum_hdf5
    return str(copyfile(filepath, tmp_path / "another.hdf5"))


def test_load_spectrum_inherits_alignment(spectrum_hdf5, another_spectrum):
    filepath, dev_values, _, _ = spectrum_hdf5
    st = FluxDepState()
    svc = LoadService(st)

    first = svc.load_spectrum(filepath, "OneTone", "bias")
    st.set_alignment(
        first,
        alignment=AlignmentPublication(flux_half=1.0, flux_int=2.0, flux_period=2.0),
        new_fluxs=st.spectrums[first].raw["dev_values"].copy(),
        new_point_fluxs=np.empty(0, dtype=np.float64),
    )

    second = svc.load_spectrum(another_spectrum, "TwoTone", "bias", inherit_from=first)
    entry = st.spectrums[second]
    assert (entry.flux_half, entry.flux_int, entry.flux_period) == (1.0, 2.0, 2.0)
    # fluxs derived from inherited alignment: (dev - 1.0)/2.0 + 0.5
    np.testing.assert_allclose(entry.raw["fluxs"], (dev_values - 1.0) / 2.0 + 0.5)


def test_load_rejects_unaligned_unseeded_inheritance_without_publication(
    spectrum_hdf5, another_spectrum
):
    filepath, *_ = spectrum_hdf5
    st = FluxDepState()
    svc = LoadService(st)
    source = svc.load_spectrum(filepath, "OneTone", "bias")
    original = st.get_spectrum(source)
    versions = st.version.snapshot()

    with pytest.raises(FailedPreconditionError):
        svc.load_spectrum(another_spectrum, "TwoTone", "bias", inherit_from=source)

    assert st.get_spectrum(source) is original
    assert st.version.snapshot() == versions


def test_load_accepts_seeded_unaligned_inheritance(
    spectrum_hdf5, another_spectrum, tmp_path
):
    filepath, *_ = spectrum_hdf5
    st = FluxDepState()
    svc = LoadService(st)
    source = svc.load_spectrum(filepath, "OneTone", "bias")
    st.set_alignment(
        source,
        alignment=AlignmentPublication(flux_half=1.0, flux_int=2.0, flux_period=2.0),
        new_fluxs=st.get_spectrum(source).raw["dev_values"].copy(),
        new_point_fluxs=np.empty(0, dtype=np.float64),
    )
    seeded = svc.load_spectrum(another_spectrum, "TwoTone", "bias", inherit_from=source)
    assert not st.get_spectrum(seeded).aligned
    third = str(copyfile(filepath, tmp_path / "third.hdf5"))
    inherited = svc.load_spectrum(third, "OneTone", "bias", inherit_from=seeded)
    entry = st.get_spectrum(inherited)
    assert entry.alignment_seeded
    assert (entry.flux_half, entry.flux_int, entry.flux_period) == (1.0, 2.0, 2.0)


def test_load_spectrum_inherit_from_unknown_raises(spectrum_hdf5):
    filepath, *_ = spectrum_hdf5
    st = FluxDepState()
    with pytest.raises(InvalidInputError) as caught:
        LoadService(st).load_spectrum(filepath, "OneTone", "bias", inherit_from="nope")
    assert caught.value.reason_code == "unknown_spectrum"
    assert st.spectrums == {}
    assert st.version.snapshot() == {}


def test_non_2d_native_load_is_nominal_invalid_input(tmp_path):
    path = LabberData(
        ("Signal", "a.u.", np.ones(3, dtype=np.complex128)),
        [("Device", "native", np.arange(3))],
    ).save(str(tmp_path / "trace"))
    st = FluxDepState()
    with pytest.raises(
        InvalidInputError, match="Labber spectrum requires two axes"
    ) as caught:
        LoadService(st).load_spectrum(path, "OneTone", "bias")
    assert path in str(caught.value)
    assert caught.value.reason_code == "spectrum_not_2d"
    assert st.spectrums == {}
    assert st.version.snapshot() == {}


def test_native_load_io_failure_remains_unexpected(tmp_path):
    st = FluxDepState()
    with pytest.raises(FileNotFoundError) as caught:
        LoadService(st).load_spectrum(str(tmp_path / "missing.hdf5"), "OneTone", "bias")
    assert not isinstance(caught.value, ExpectedError)
    assert st.spectrums == {}
    assert st.version.snapshot() == {}


# --- transpose -------------------------------------------------------------


def test_load_transpose_recovers_canonical_axes(transposed_spectrum_hdf5):
    """A legacy x=freq/y=flux file loaded with transpose_axes=True must come back
    with dev_values=flux and freqs in GHz."""
    filepath, flux, freqs_ghz, _signals = transposed_spectrum_hdf5
    st = FluxDepState()
    name = LoadService(st).load_spectrum(
        filepath, "OneTone", "bias", transpose_axes=True
    )
    entry = st.spectrums[name]
    np.testing.assert_allclose(entry.raw["dev_values"], flux)
    np.testing.assert_allclose(entry.raw["freqs"], freqs_ghz)
    assert entry.raw["signals"].shape == (len(flux), len(freqs_ghz))


def test_load_without_transpose_keeps_legacy_axes_wrong(transposed_spectrum_hdf5):
    """Sanity: loading the legacy file WITHOUT transpose mis-reads the axes
    (freqs ≈ 0 after the Hz→GHz scaling of what is really the flux axis)."""
    filepath, _flux, _freqs_ghz, _signals = transposed_spectrum_hdf5
    st = FluxDepState()
    name = LoadService(st).load_spectrum(filepath, "OneTone", "bias")
    entry = st.spectrums[name]
    # dev_values would be the freq axis (Hz, ~5e9), not the flux range
    assert entry.raw["dev_values"].max() > 1e6  # clearly not the flux range


# --- inherit seeding -------------------------------------------------------


def test_inherited_load_marks_alignment_seeded(spectrum_hdf5, another_spectrum):
    filepath, *_ = spectrum_hdf5
    st = FluxDepState()
    svc = LoadService(st)
    first = svc.load_spectrum(filepath, "OneTone", "bias")
    assert st.spectrums[first].alignment_seeded is False  # fresh load
    st.set_alignment(
        first,
        alignment=AlignmentPublication(flux_half=1.0, flux_int=2.0, flux_period=2.0),
        new_fluxs=st.spectrums[first].raw["dev_values"].copy(),
        new_point_fluxs=np.empty(0, dtype=np.float64),
    )
    second = svc.load_spectrum(another_spectrum, "TwoTone", "bias", inherit_from=first)
    # inheriting a spectrum's alignment marks the new one as seeded
    assert st.spectrums[second].alignment_seeded is True
    assert st.spectrums[second].flux_half == 1.0


# --- processed reload ------------------------------------------------------


def test_processed_projection_uses_affine_offset_without_counting_snapshot_twice(
    tmp_path,
):
    from zcu_tools.analysis.fluxdep.io import dump_spectrums
    from zcu_tools.analysis.fluxdep.models import SpectrumResult

    empty = np.empty(0, dtype=np.float64)
    result = SpectrumResult(
        offset=0.75,
        period=-2.0,
        device="bias",
        unit="A",
        device_snapshot={
            "bias": {"value": 99.0, "unit": "A"},
            "coil": {"value": 0.002, "unit": "A"},
        },
        spectrum={
            "dev_values": np.array([0.0, 1.0]),
            "fluxs": np.array([0.75, 0.25]),
            "freqs": np.array([4.0]),
            "signals": np.array([[1j], [2j]]),
        },
        points={"dev_values": empty, "fluxs": empty, "freqs": empty},
    )
    path = str(tmp_path / "processed.hdf5")
    dump_spectrums(path, {"scan": result})
    state = FluxDepState()
    LoadService(state).load_processed_spectrums(path)
    entry = state.get_spectrum("scan")
    assert (entry.flux_half, entry.flux_int, entry.flux_period) == (0.5, 1.5, -2.0)
    assert (entry.device, entry.unit) == ("bias", "A")
    assert entry.device_snapshot == result.get("device_snapshot")
    np.testing.assert_array_equal(entry.raw["fluxs"], [0.75, 0.25])


@pytest.mark.parametrize("empty", [False, True])
def test_load_processed_roundtrip(spectrum_hdf5, tmp_path, empty):
    from zcu_tools.gui.app.fluxdep.services.alignment import (
        AlignmentService,
        PointsService,
    )
    from zcu_tools.gui.app.fluxdep.services.export import ExportService

    # build + export a processed spectrum
    filepath, *_ = spectrum_hdf5
    st = FluxDepState()
    name = LoadService(st).load_spectrum(filepath, "OneTone", "bias")
    AlignmentService(st).set_alignment(name, flux_half=0.0, flux_int=1.0)
    PointsService(st).set_points(
        name,
        np.empty(0) if empty else np.array([0.0, 2.0]),
        np.empty(0) if empty else np.array([5.0, 5.5]),
    )
    out = str(tmp_path / "spectrums.hdf5")
    ExportService(st).export_spectrums(filepath=out)

    # restore into a fresh state
    st2 = FluxDepState()
    names = LoadService(st2).load_processed_spectrums(out)
    assert names == ["Q1_flux_1.hdf5"]
    entry = st2.spectrums["Q1_flux_1.hdf5"]
    assert entry.aligned is True
    assert entry.points_completed is True
    assert entry.spec_type == "OneTone"  # type now persisted (was lost → TwoTone)
    assert entry.flux_period == 2.0
    np.testing.assert_allclose(entry.points["freqs"], [] if empty else [5.0, 5.5])
    assert entry.point_count == (0 if empty else 2)
    raw_identity = LoadService(st2).load_spectrum(filepath, "OneTone", "bias")
    reloaded = st2.spectrums[raw_identity]
    assert not reloaded.points_completed and not reloaded.aligned
    assert reloaded.point_count == 0
