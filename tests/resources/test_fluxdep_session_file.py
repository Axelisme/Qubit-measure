"""Public spectrums v3 file contract, using only synthetic spectra."""

from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
from zcu_tools.analysis.fluxdep.native import (
    project_labber_spectrum,
    project_native_spectrum,
)
from zcu_tools.analysis.fluxdep.onetone import OneTonePickState
from zcu_tools.analysis.fluxdep.search import (
    ExplainedPoints,
    ParamBounds,
    TransitionPoints,
)
from zcu_tools.analysis.fluxdep.twotone.detect import (
    MergeParams,
    PeakSourceParams,
    SignalProcessingParams,
    Source2Params,
    TwoToneDetectorParams,
)
from zcu_tools.datafile import (
    Container,
    ContainerAttrs,
    ContainerV4,
    DataArray,
    LabberData,
    read_spectrum_source,
    save_v4,
)
from zcu_tools.resources.fluxdep_session_file import (
    FluxdepAlignment,
    FluxdepFit,
    FluxdepSearchPoints,
    FluxdepSearchSettings,
    FluxdepSession,
    FluxdepSpectrum,
    FluxdepTwoTonePick,
    load_fluxdep_session,
    save_fluxdep_session,
)


def test_round_trips_native_and_labber_scans_without_their_source_files(tmp_path: Path):
    native_path = tmp_path / "z" / "scan" / "data.h5"
    labber_path = tmp_path / "a" / "scan" / "data.h5"
    for path in (native_path, labber_path):
        path.parent.mkdir(parents=True)
    signal = np.array([[1j, 2j], [3j, 4j], [5j, 6j]])
    bias = np.array([2.0, -1.0])
    freq = np.array([6e9, 4e9, 5e9])
    save_v4(
        native_path,
        ContainerV4(
            vars={
                "f": DataArray(freq, unit="Hz"),
                "bias": DataArray(bias, unit="mA"),
                "iq": DataArray(signal, ("f", "bias"), "a.u."),
            },
            groups={},
            docs={},
            attrs=ContainerAttrs("4.0", "synthetic", None, {}),
        ),
    )
    labber_hdf5 = labber_path.with_suffix(".hdf5")
    LabberData(
        ("S21", "arb", signal + 1), [("bias", "V", bias), ("f", "Hz", freq)]
    ).save(str(labber_hdf5))
    labber_hdf5.rename(labber_path)
    native = read_spectrum_source(str(native_path))
    labber = read_spectrum_source(str(labber_path))
    assert isinstance(native, Container)
    assert isinstance(labber, LabberData)
    native_scan = project_native_spectrum(native, variable="iq", device_axis="bias")
    labber_scan = project_labber_spectrum(labber)
    session = FluxdepSession(
        spectrums={
            str(native_path): FluxdepSpectrum(
                spec_type="OneTone",
                device="coil",
                unit=native_scan.unit,
                dev_values=native_scan.dev_values,
                freqs_ghz=native_scan.freqs_mhz / 1000,
                signals=native_scan.signals,
            ),
            str(labber_path): FluxdepSpectrum(
                spec_type="TwoTone",
                device="gate",
                unit=labber_scan.unit,
                dev_values=labber_scan.dev_values,
                freqs_ghz=labber_scan.freqs_mhz / 1000,
                signals=labber_scan.signals,
            ),
        },
    )
    destination = str(tmp_path / "spectrums.hdf5")
    save_fluxdep_session(destination, session)
    native_path.unlink()
    labber_path.unlink()

    loaded = load_fluxdep_session(destination).spectrums

    assert list(loaded) == [str(native_path), str(labber_path)]
    for scan in loaded.values():
        np.testing.assert_array_equal(scan.dev_values, [2.0, -1.0])
        np.testing.assert_array_equal(scan.freqs_ghz, [6.0, 4.0, 5.0])
        assert scan.alignment is None
        assert scan.points is None
    native_copy, labber_copy = loaded.values()
    assert (native_copy.spec_type, native_copy.device, native_copy.unit) == (
        "OneTone",
        "coil",
        "mA",
    )
    assert (labber_copy.spec_type, labber_copy.device, labber_copy.unit) == (
        "TwoTone",
        "gate",
        "native",
    )
    np.testing.assert_array_equal(native_copy.signals, [[1j, 3j, 5j], [2j, 4j, 6j]])
    np.testing.assert_array_equal(
        labber_copy.signals, [[1 + 1j, 1 + 3j, 1 + 5j], [1 + 2j, 1 + 4j, 1 + 6j]]
    )


def _scan():
    return FluxdepSpectrum(
        spec_type="TwoTone",
        device="coil",
        unit="mA",
        dev_values=np.array([-2.0, 0.0]),
        freqs_ghz=np.array([4.0, 4.02, 4.04]),
        signals=np.array([[1j, 2j, 3j], [4j, 5j, 6j]]),
    )


def test_round_trips_independent_alignment_and_point_publications(tmp_path: Path):
    path = str(tmp_path / "spectrums.hdf5")
    scan = _scan()
    align = FluxdepAlignment(half=-2.0, integer=0.0, period=-4.0)
    anchor = "/origin/anchor.h5"
    snapshot = {
        "coil": {"value": -1.5, "unit": "mA"},
        "gate": {"value": 0.125, "unit": "V"},
    }
    session = FluxdepSession(
        spectrums={
            "independent-picks": replace(
                scan,
                flux_jump=True,
                points={
                    "dev_values": np.array([-2.0]),
                    "freqs": np.array([4.02]),
                },
            ),
            "follower": replace(
                scan,
                alignment=replace(align, source=anchor),
                flux_jump=True,
                points={"dev_values": np.empty(0), "freqs": np.empty(0)},
                device_snapshot={},
            ),
            anchor: replace(scan, alignment=align, device_snapshot=snapshot),
        }
    )
    save_fluxdep_session(path, session)

    picked, follower, original = load_fluxdep_session(path).spectrums.values()

    assert picked.alignment is None and picked.flux_jump is True
    assert picked.device_snapshot is None
    assert picked.points is not None
    assert picked.points.keys() == {"dev_values", "freqs"}
    np.testing.assert_array_equal(picked.points["dev_values"], [-2.0])
    np.testing.assert_array_equal(picked.points["freqs"], [4.02])
    assert follower.alignment == FluxdepAlignment(
        half=-2.0, integer=0.0, period=-4.0, source=anchor
    )
    assert follower.flux_jump is True and follower.device_snapshot == {}
    assert follower.points is not None
    assert follower.points["dev_values"].shape == follower.points["freqs"].shape == (0,)
    assert original.alignment == FluxdepAlignment(half=-2.0, integer=0.0, period=-4.0)
    assert original.points is None and original.flux_jump is False
    assert original.device_snapshot == snapshot


def test_round_trips_picker_inputs_without_running_pickers(tmp_path: Path):
    path = str(tmp_path / "spectrums.hdf5")
    params = TwoToneDetectorParams(
        signal=SignalProcessingParams(sg_window_mhz=100.0, median_window_mhz=None),
        source1=PeakSourceParams(nfa=0.5, prominence=1.25, max_fwhm_mhz=25.0),
        source2=Source2Params(
            peaks=PeakSourceParams(nfa=2.0),
            min_cell_amplitude=2.0,
            max_slope_mhz_per_trace=20.0,
            clip=4.0,
            smoothing_sigma_mhz=15.0,
        ),
        merge=MergeParams(min_spacing_mhz=5.0, extent_traces=4),
    )
    two_mask = np.array([[True, True, False], [True, False, False]])
    filter_mask = np.array([[False, True, False], [False, True, False]])
    one = OneTonePickState(threshold=2.75, peak_indices=(1,))
    save_fluxdep_session(
        path,
        FluxdepSession(
            spectrums={
                "two": replace(
                    _scan(),
                    twotone=FluxdepTwoTonePick(params=params, mask=two_mask),
                    region_mask=filter_mask,
                ),
                "one": replace(_scan(), spec_type="OneTone", onetone=one),
            }
        ),
    )

    two_copy, one_copy = load_fluxdep_session(path).spectrums.values()

    assert two_copy.twotone is not None
    assert two_copy.twotone.params == params
    np.testing.assert_array_equal(two_copy.twotone.mask, two_mask)
    np.testing.assert_array_equal(two_copy.region_mask, filter_mask)
    assert one_copy.onetone == one
    assert one_copy.region_mask is None and one_copy.twotone is None
    assert one_copy.points is None and two_copy.points is None


def test_round_trips_unsubmitted_search_settings_and_an_existing_fit_independently(
    tmp_path: Path,
):
    path = str(tmp_path / "spectrums.hdf5")
    settings = FluxdepSearchSettings(
        database=str(tmp_path / "unavailable-db.h5"),
        bounds=ParamBounds(EJ=(4.5, 10.0), EC=(0.55, 2.0), EL=(0.5, 1.5)),
        transitions={
            "transitions": [(1, 2), (0, 1)],
            "mirror blue": [(0, 2)],
            "transitions2": [],
            "r_f": 5.0,
            "sample_f": 9.0,
        },
    )
    session = FluxdepSession(spectrums={"scan": _scan()}, search_settings=settings)
    save_fluxdep_session(path, session)

    unsubmitted = load_fluxdep_session(path)
    assert unsubmitted.search_settings == settings
    assert unsubmitted.fit is None and unsubmitted.search_points is None

    fit = FluxdepFit(
        params=(4.0, 1.0, 0.75),
        explained=ExplainedPoints(
            points=1,
            total=2,
            per_transition=(
                TransitionPoints("transitions 0-1", 1),
                TransitionPoints("transitions 0-1", 0),
            ),
        ),
    )
    save_fluxdep_session(
        path,
        replace(
            session,
            fit=fit,
            search_points=FluxdepSearchPoints(
                fluxs=np.array([1.125, -0.25]), freqs_ghz=np.array([4.05, 5.5])
            ),
        ),
        replace=True,
    )

    with h5py.File(path, "r") as stored:
        assert stored.attrs["version"] == 3
        stored_fit = stored["fit"]
        assert isinstance(stored_fit, h5py.Group)
        assert "best_distance" not in stored_fit.attrs and "quality" not in stored_fit
        counts = stored_fit["explained"]
        assert isinstance(counts, h5py.Group)
        assert (counts.attrs["points"], counts.attrs["total"]) == (1, 2)
        row = counts["per_transition/01"]
        assert isinstance(row, h5py.Group)
        assert (row.attrs["transition"], row.attrs["points"]) == ("transitions 0-1", 0)

    resumed = load_fluxdep_session(path)
    assert resumed.search_settings == settings
    assert resumed.fit == fit  # The edited EJ bounds exclude this previous fit.
    assert resumed.search_points is not None
    np.testing.assert_array_equal(resumed.search_points.fluxs, [1.125, -0.25])
    np.testing.assert_array_equal(resumed.search_points.freqs_ghz, [4.05, 5.5])


def test_reopens_and_resaves_v3_fit_with_legacy_summary(tmp_path: Path):
    old_path = tmp_path / "legacy.hdf5"
    fit = FluxdepFit(params=(3.596, 0.941, 0.570))
    save_fluxdep_session(
        str(old_path), FluxdepSession(spectrums={"scan": _scan()}, fit=fit)
    )
    with h5py.File(old_path, "r+") as stored:
        old_fit = stored["fit"]
        assert isinstance(old_fit, h5py.Group)
        old_fit.attrs["best_distance"] = 0.05
        quality = old_fit.create_group("quality")
        quality.attrs.update(mean=0.05, outliers=0, outlier_threshold=0.15)
        row = quality.create_group("per_transition/00")
        row.attrs.update(transition="transitions 0-1", points=2, mean=0.05, max=0.06)

    reopened = load_fluxdep_session(str(old_path))
    assert reopened.fit == fit
    new_path = tmp_path / "resaved.hdf5"
    save_fluxdep_session(str(new_path), reopened)
    with h5py.File(new_path, "r") as stored:
        assert stored.attrs["version"] == 3
        new_fit = stored["fit"]
        assert isinstance(new_fit, h5py.Group)
        assert "best_distance" not in new_fit.attrs and "quality" not in new_fit
        assert "explained" not in new_fit
    assert load_fluxdep_session(str(new_path)).fit == fit


def test_rejects_transition_levels_that_cannot_be_saved_as_int64(tmp_path: Path):
    path = tmp_path / "spectrums.hdf5"
    settings = FluxdepSearchSettings(
        database="unused.h5",
        bounds=ParamBounds(EJ=(4.5, 10.0), EC=(0.55, 2.0), EL=(0.5, 1.5)),
        transitions={"transitions": [(0, 1)]},
    )
    session = FluxdepSession(spectrums={"scan": _scan()}, search_settings=settings)
    save_fluxdep_session(str(path), session)
    original = path.read_bytes()
    too_large = 2**63
    invalid = replace(settings, transitions={"transitions": [(0, too_large)]})
    with pytest.raises(ValueError, match="level index exceeds int64"):
        save_fluxdep_session(
            str(path), replace(session, search_settings=invalid), replace=True
        )
    assert path.read_bytes() == original

    dataset = "search_settings/transitions/transitions"
    with h5py.File(path, "r+") as file:
        del file[dataset]
        file.create_dataset(dataset, data=np.array([[0, too_large]], dtype=np.uint64))
    with pytest.raises(ValueError, match="level index exceeds int64"):
        load_fluxdep_session(str(path))


@pytest.mark.parametrize("header", [None, 2, 3.0, 4])
def test_rejects_non_v3_header_even_with_an_empty_spectrums_group(
    tmp_path: Path, header: int | float | None
):
    path = str(tmp_path / "invalid.h5")
    with h5py.File(path, "x") as file:
        if header is not None:
            file.attrs["format"] = "zcu.fluxdep-spectrums"
            file.attrs["version"] = header
        file.create_group("spectrums")

    with pytest.raises(ValueError, match="version"):
        load_fluxdep_session(path)


def test_rejects_v3_with_a_signal_grid_that_does_not_fit_its_axes(tmp_path: Path):
    path = str(tmp_path / "wrong-shape.h5")
    save_fluxdep_session(path, FluxdepSession(spectrums={"source": _scan()}))
    with h5py.File(path, "r+") as file:
        del file["spectrums/00_source/spectrum/signals"]
        file.create_dataset(
            "spectrums/00_source/spectrum/signals", data=np.ones((3, 2), dtype=complex)
        )

    with pytest.raises(ValueError, match="signals.*shape"):
        load_fluxdep_session(path)


def test_rejects_v3_with_an_unavailable_alignment_source(tmp_path: Path):
    path = str(tmp_path / "dangling-alignment.h5")
    scan = replace(
        _scan(), alignment=FluxdepAlignment(half=1.0, integer=0.0, period=2.0)
    )
    save_fluxdep_session(path, FluxdepSession(spectrums={"source": scan}))
    with h5py.File(path, "r+") as file:
        stored = file["spectrums/00_source/alignment"]
        assert isinstance(stored, h5py.Group)
        stored.attrs["source"] = "absent"

    with pytest.raises(ValueError, match="alignment source.*absent"):
        load_fluxdep_session(path)


def test_rejects_v3_without_a_spectrum_collection(tmp_path: Path):
    path = str(tmp_path / "missing-collection.h5")
    with h5py.File(path, "x") as file:
        file.attrs["format"] = "zcu.fluxdep-spectrums"
        file.attrs["version"] = 3

    with pytest.raises(ValueError, match="spectrums"):
        load_fluxdep_session(path)


@pytest.mark.parametrize(
    "alignment",
    [
        FluxdepAlignment(half=True, integer=0.0, period=2.0),
        FluxdepAlignment(half=1.0, integer=False, period=2.0),
    ],
    ids=["half", "integer"],
)
def test_boolean_alignment_cannot_overwrite_a_session(
    tmp_path: Path, alignment: FluxdepAlignment
):
    path = tmp_path / "spectrums.hdf5"
    save_fluxdep_session(str(path), FluxdepSession(spectrums={"old": _scan()}))
    original = path.read_bytes()

    scan = replace(_scan(), alignment=alignment)
    with pytest.raises(ValueError, match="alignment/(half|integer).*finite number"):
        save_fluxdep_session(
            str(path), FluxdepSession(spectrums={"new": scan}), replace=True
        )

    assert path.read_bytes() == original
    assert list(load_fluxdep_session(str(path)).spectrums) == ["old"]
    assert list(tmp_path.iterdir()) == [path]


def test_failed_explicit_overwrite_leaves_original_file_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    path = tmp_path / "spectrums.hdf5"
    first = FluxdepSession(spectrums={"old": _scan()})
    save_fluxdep_session(str(path), first)
    original = path.read_bytes()

    create_dataset = h5py.Group.create_dataset

    def failing_dataset(group: h5py.Group, name: str, *args, **kwargs):
        if name == "signals":
            raise OSError("synthetic write failure after writing the axes")
        return create_dataset(group, name, *args, **kwargs)

    # Save exposes no writer injection; intercept only HDF5's mid-write failure.
    monkeypatch.setattr(h5py.Group, "create_dataset", failing_dataset)
    with pytest.raises(OSError, match="synthetic write failure"):
        save_fluxdep_session(
            str(path), FluxdepSession(spectrums={"new": _scan()}), replace=True
        )

    assert path.read_bytes() == original
    assert list(load_fluxdep_session(str(path)).spectrums) == ["old"]
    assert list(tmp_path.iterdir()) == [path]


def test_saving_without_permission_does_not_replace_occupied_path(tmp_path: Path):
    path = tmp_path / "spectrums.hdf5"
    path.write_bytes(b"another writer's work")

    with pytest.raises(FileExistsError):
        save_fluxdep_session(str(path), FluxdepSession(spectrums={"new": _scan()}))

    assert path.read_bytes() == b"another writer's work"
    assert list(tmp_path.iterdir()) == [path]
