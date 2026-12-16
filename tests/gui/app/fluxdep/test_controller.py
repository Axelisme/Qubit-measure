"""Tests for the fluxdep-gui Controller façade — pipeline actions emit events."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from zcu_tools.analysis.fluxdep.search import ParamBounds
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.event_bus import (
    ActiveSpectrumChangedPayload,
    FluxJumpChangedPayload,
    Payload,
    SelectionChangedPayload,
    SpectrumAddedPayload,
    SpectrumChangedPayload,
    SpectrumRemovedPayload,
)
from zcu_tools.gui.app.fluxdep.state import FluxDepState
from zcu_tools.gui.expected_error import FailedPreconditionError

from tests.gui.app.fluxdep._interactive_runtime import InteractiveQueue
from tests.gui.app.fluxdep._points import synthetic_pick_state
from tests.gui.app.fluxdep._regions import full_regions


def _ctrl() -> Controller:
    return Controller(FluxDepState())


def _record[P: Payload](ctrl: Controller, payload_type: type[P]) -> list[P]:
    seen: list[P] = []
    ctrl.bus.subscribe(payload_type, lambda p: seen.append(p))
    return seen


def test_load_spectrum_emits_added(spectrum_hdf5):
    filepath, *_ = spectrum_hdf5
    ctrl = _ctrl()
    seen = _record(ctrl, SpectrumAddedPayload)
    name = ctrl.load_spectrum(filepath, "OneTone", "bias")
    assert name in ctrl.state.spectrums
    assert [p.name for p in seen] == [name]


def test_set_alignment_emits_changed(spectrum_hdf5):
    filepath, *_ = spectrum_hdf5
    ctrl = _ctrl()
    name = ctrl.load_spectrum(filepath, "OneTone", "bias")
    seen = _record(ctrl, SpectrumChangedPayload)
    ctrl.set_alignment(name, flux_half=0.0, flux_int=1.0)
    assert ctrl.state.spectrums[name].aligned is True
    assert [p.name for p in seen] == [name]


def test_flux_jump_is_a_versionless_fact(cross_controller, search_database_hdf5):
    ctrl = cross_controller
    state = ctrl.state
    ctrl.link_alignment("b", "a")
    regions = full_regions(state, erased={"b": [(0, 0)]})
    ctrl.set_selection(regions, 0.0)
    ctrl.set_fit_params(
        search_database_hdf5,
        ParamBounds(EJ=(3.0, 12.0), EC=(0.3, 1.5), EL=(0.2, 1.2)),
        {"transitions": [(0, 1)]},
        None,
        None,
    )
    state.set_fit_result((5.0, 1.0, 0.5))
    assert not state.get_spectrum("b").flux_jump

    versions = state.version.snapshot()
    pipeline = state.pipeline_snapshot()
    ctrl.capture_search()
    marked = _record(ctrl, FluxJumpChangedPayload)
    edited = _record(ctrl, SpectrumChangedPayload)

    ctrl.set_flux_jump("b", flux_jump=True)
    after = state.get_spectrum("b")
    assert after.flux_jump
    ctrl.set_flux_jump("b", flux_jump=True)
    assert [(p.name, p.flux_jump) for p in marked] == [("b", True)]
    assert state.version.snapshot() == versions
    assert state.pipeline_snapshot() == pipeline
    assert state.fit.params == (5.0, 1.0, 0.5)
    assert not state.fit_stale_reasons
    assert after.alignment_source == "a"
    assert (after.flux_half, after.flux_int) == (0.5, 1.0)
    np.testing.assert_array_equal(after.region_mask, regions["b"])
    ctrl.capture_search()

    ctrl.set_flux_jump("b", flux_jump=False)
    assert not state.get_spectrum("b").flux_jump
    assert [(p.name, p.flux_jump) for p in marked] == [("b", True), ("b", False)]
    assert not edited


def test_set_points_emits_changed(spectrum_hdf5):
    filepath, *_ = spectrum_hdf5
    ctrl = _ctrl()
    name = ctrl.load_spectrum(filepath, "OneTone", "bias")
    ctrl.set_alignment(name, flux_half=0.0, flux_int=1.0)
    seen = _record(ctrl, SpectrumChangedPayload)
    ctrl.set_points(
        name,
        np.array([0.0, 1.0]),
        np.array([5.0, 5.1]),
        synthetic_pick_state(ctrl.state, name),
    )
    assert ctrl.state.spectrums[name].points_completed is True
    assert len(seen) == 1


def test_set_active_emits(spectrum_hdf5):
    filepath, *_ = spectrum_hdf5
    ctrl = _ctrl()
    name = ctrl.load_spectrum(filepath, "OneTone", "bias")
    seen = _record(ctrl, ActiveSpectrumChangedPayload)
    ctrl.set_active_spectrum(name)
    assert ctrl.state.active_spectrum == name
    assert [p.name for p in seen] == [name]


def test_remove_spectrum_emits(spectrum_hdf5):
    filepath, *_ = spectrum_hdf5
    ctrl = _ctrl()
    name = ctrl.load_spectrum(filepath, "OneTone", "bias")
    seen = _record(ctrl, SpectrumRemovedPayload)
    ctrl.remove_spectrum(name)
    assert name not in ctrl.state.spectrums
    assert [p.name for p in seen] == [name]


def test_selection_pipeline_emits(spectrum_hdf5):
    filepath, *_ = spectrum_hdf5
    ctrl = _ctrl()
    name = ctrl.load_spectrum(filepath, "OneTone", "bias")
    ctrl.set_alignment(name, flux_half=0.0, flux_int=1.0)
    ctrl.set_points(
        name,
        np.array([0.0, 1.0, 2.0]),
        np.array([5.0, 5.1, 5.2]),
        synthetic_pick_state(ctrl.state, name),
    )
    seen = _record(ctrl, SelectionChangedPayload)
    ctrl.set_selection(full_regions(ctrl.state), 0.0)
    assert ctrl.state.get_spectrum(name).region_mask is not None
    assert len(seen) == 1


def test_realigning_keeps_native_points_and_updates_search_inputs(
    spectrum_hdf5,
    search_database_hdf5,
):
    ctrl = _ctrl()
    name = ctrl.load_spectrum(spectrum_hdf5[0], "TwoTone", "bias")
    ctrl.set_points(
        name,
        np.array([2.0, 0.0]),
        np.array([5.5, 5.0]),
        synthetic_pick_state(ctrl.state, name),
    )
    points = ctrl.state.get_spectrum(name).points
    assert set(points) == {"dev_values", "freqs"}
    np.testing.assert_array_equal(points["dev_values"], [0.0, 2.0])
    np.testing.assert_array_equal(points["freqs"], [5.0, 5.5])
    ctrl.set_fit_params(
        search_database_hdf5,
        ParamBounds(EJ=(3.0, 12.0), EC=(0.3, 1.5), EL=(0.2, 1.2)),
        {"transitions": [(0, 1)]},
        None,
        None,
    )
    with pytest.raises(FailedPreconditionError, match="Align"):
        ctrl.interactive.begin_cross_selection()
    with pytest.raises(FailedPreconditionError, match="Align"):
        ctrl.capture_search()

    ctrl.set_alignment(name, 0.0, 2.0)
    np.testing.assert_allclose(ctrl.derive_pointcloud()[0], [0.5, 1.0])
    ctrl.set_selection(full_regions(ctrl.state, erased={name: [(3, 0), (4, 0)]}), 0.0)
    before = ctrl.capture_search()
    assert ctrl.set_alignment(name, 2.0, 4.0) == ["fit"]

    current = ctrl.state.get_spectrum(name).points
    assert set(current) == {"dev_values", "freqs"}
    np.testing.assert_array_equal(current["dev_values"], [0.0, 2.0])
    np.testing.assert_array_equal(current["freqs"], [5.0, 5.5])
    j6 = ctrl.interactive.begin_cross_selection()
    (spectrum,) = j6.read_inputs().spectrums
    np.testing.assert_allclose(spectrum.point_fluxs(), [0.0, 0.5])
    np.testing.assert_allclose(ctrl.selected_pointcloud()[0], [0.5])
    np.testing.assert_allclose(ctrl.capture_search().fluxs, [0.5])
    np.testing.assert_allclose(before.fluxs, [1.0])


# --- database-search fit (v2) ----------------------------------------------


def _fit_db_file(tmp_path) -> str:
    import h5py

    M, L = 21, 4
    fluxs = np.linspace(0.0, 0.5, M).astype(np.float64)
    params = np.array([[3.0, 1.0, 0.5], [5.0, 1.2, 0.4]], dtype=np.float64)
    energies = np.zeros((len(params), M, L), dtype=np.float64)
    for n, (EJ, EC, EL) in enumerate(params):
        for lvl in range(L):
            energies[n, :, lvl] = lvl * (EC + EL) + EJ * np.cos(2 * np.pi * fluxs) * 0.1
    path = tmp_path / "db.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("fluxs", data=fluxs)
        f.create_dataset("params", data=params)
        f.create_dataset("energies", data=energies)
    return str(path)


def _seed_aligned_points(ctrl: Controller) -> None:
    from zcu_tools.analysis.fluxdep.models import NativePoints
    from zcu_tools.analysis.spectrum import SpectrumData
    from zcu_tools.gui.app.fluxdep.state import SpectrumEntry

    fluxs = np.array([0.0, 0.1, 0.2, 0.3])
    raw = SpectrumData(
        dev_values=fluxs.copy(),
        fluxs=fluxs.copy(),
        freqs=np.linspace(4.0, 6.0, 5).astype(np.float64),
        signals=np.zeros((4, 5), dtype=np.complex128),
    )
    points = NativePoints(
        dev_values=fluxs.copy(),
        freqs=np.array([5.0, 5.1, 5.2, 5.3]),
    )
    ctrl.state.put_spectrum(
        SpectrumEntry(
            name="s1",
            spec_type="TwoTone",
            raw=raw,
            points=points,
            flux_half=0.5,
            flux_int=1.0,
            flux_period=1.0,
            aligned=True,
            points_completed=True,
        )
    )


def test_set_fit_params_emits_fit_changed(tmp_path):
    from zcu_tools.analysis.fluxdep.models import TransitionDict
    from zcu_tools.gui.app.fluxdep.event_bus import FitChangedPayload

    ctrl = _ctrl()
    seen = _record(ctrl, FitChangedPayload)
    ctrl.set_fit_params(
        _fit_db_file(tmp_path),
        ParamBounds(EJ=(0.1, 50.0), EC=(0.01, 10.0), EL=(0.01, 10.0)),
        TransitionDict({"transitions": [(0, 1)]}),
        0.0,
        0.0,
    )
    assert len(seen) == 1
    assert ctrl.state.fit.search_db != ""


def test_compute_search_does_not_emit_or_record(tmp_path):
    from zcu_tools.analysis.fluxdep.models import TransitionDict
    from zcu_tools.gui.app.fluxdep.event_bus import FitChangedPayload

    ctrl = _ctrl()
    _seed_aligned_points(ctrl)
    ctrl.set_fit_params(
        _fit_db_file(tmp_path),
        ParamBounds(EJ=(0.1, 50.0), EC=(0.01, 10.0), EL=(0.01, 10.0)),
        TransitionDict({"transitions": [(0, 1), (0, 2)]}),
        0.0,
        0.0,
    )
    seen = _record(ctrl, FitChangedPayload)
    inputs = ctrl.capture_search()
    result = ctrl.compute_search(inputs)
    # compute_search is pure: no event, no recorded result
    assert seen == []
    assert ctrl.state.fit.params is None
    # recording it emits + writes
    ctrl.record_search_result(result, inputs)
    assert len(seen) == 1
    assert ctrl.state.fit.has_result


def test_search_database_records_and_emits(tmp_path):
    from zcu_tools.analysis.fluxdep.models import TransitionDict
    from zcu_tools.gui.app.fluxdep.event_bus import FitChangedPayload

    ctrl = _ctrl()
    _seed_aligned_points(ctrl)
    ctrl.set_fit_params(
        _fit_db_file(tmp_path),
        ParamBounds(EJ=(0.1, 50.0), EC=(0.01, 10.0), EL=(0.01, 10.0)),
        TransitionDict({"transitions": [(0, 1), (0, 2)]}),
        0.0,
        0.0,
    )
    seen = _record(ctrl, FitChangedPayload)
    result = ctrl.search_database()
    assert len(result.params) == 3
    assert ctrl.state.fit.has_result
    assert len(seen) == 1


@pytest.mark.parametrize("has_fit", [False, True])
def test_export_requires_fit_and_at_least_one_aligned_spectrum(
    tmp_path: Path, *, has_fit: bool
) -> None:
    ctrl = _ctrl()
    if has_fit:
        ctrl.state.set_fit_result((5.0, 1.2, 0.4))
    path = tmp_path / "predictor.json"

    with pytest.raises(FailedPreconditionError) as caught:
        ctrl.export_params(str(path))

    assert caught.value.reason_code == (
        "no_aligned_spectrum" if has_fit else "no_fit_result"
    )
    assert not path.exists()


def test_pending_sample_does_not_allow_predictor_export(
    twotone_controller: Controller, tmp_path: Path
) -> None:
    queue = InteractiveQueue()
    ctrl = Controller(twotone_controller.state, interactive_background=queue.submit)
    ctrl.interactive.begin_twotone_pick("two")
    ctrl.state.set_fit_result((5.0, 1.2, 0.4))
    path = tmp_path / "predictor.json"
    try:
        with pytest.raises(FailedPreconditionError, match="Wait for Sample"):
            ctrl.export_params(str(path))
        assert not path.exists()
        queue.jobs[0].complete()
        assert ctrl.export_params(str(path)).savepath == path
    finally:
        ctrl.interactive.dispose()


def test_standalone_export_keeps_fit_but_uses_current_alignment(tmp_path: Path) -> None:
    ctrl = _ctrl()
    _seed_aligned_points(ctrl)
    ctrl.state.set_fit_result((5.0, 1.2, 0.4))
    path = tmp_path / "predictor.json"

    initial = ctrl.export_params(str(path))
    ctrl.set_selection(full_regions(ctrl.state, erased={"s1": [(0, 0)]}), 0.0)
    filtered = ctrl.export_params(str(path))
    ctrl.set_alignment("s1", flux_half=0.3, flux_int=1.3)
    edited = ctrl.export_params(str(path))

    assert filtered.frame == initial.frame
    assert edited.params == initial.params == (5.0, 1.2, 0.4)
    assert edited.frame.offset == pytest.approx(0.35)
    assert edited.frame.devices["unnamed_device"].period == pytest.approx(2.0)


# --- spectrum_rows: one row of published facts per spectrum ----------------


def _stages(ctrl: Controller) -> list[tuple[str, str, str, int]]:
    return [
        (row.name, row.spec_type, row.stage, row.point_count)
        for row in ctrl.spectrum_rows()
    ]


def test_spectrum_rows_report_published_stage_and_point_count(spectrum_hdf5):
    filepath, *_ = spectrum_hdf5
    ctrl = _ctrl()
    name = ctrl.load_spectrum(filepath, "OneTone", "bias")
    assert _stages(ctrl) == [(name, "OneTone", "loaded", 0)]
    ctrl.set_alignment(name, flux_half=0.0, flux_int=1.0)
    assert _stages(ctrl) == [(name, "OneTone", "aligned", 0)]
    ctrl.set_points(
        name,
        np.array([0.0, 1.0]),
        np.array([5.0, 5.1]),
        synthetic_pick_state(ctrl.state, name),
    )
    assert _stages(ctrl) == [(name, "OneTone", "sampled", 2)]


def test_spectrum_rows_count_zero_point_completion_as_sampled(spectrum_hdf5):
    filepath, *_ = spectrum_hdf5
    ctrl = _ctrl()
    name = ctrl.load_spectrum(filepath, "OneTone", "bias")
    ctrl.set_alignment(name, flux_half=0.0, flux_int=1.0)
    ctrl.set_points(
        name, np.empty(0), np.empty(0), synthetic_pick_state(ctrl.state, name)
    )
    assert _stages(ctrl) == [(name, "OneTone", "sampled", 0)]


def test_spectrum_rows_count_only_published_filter_exclusions(cross_controller):
    ctrl = cross_controller

    def excluded() -> list[tuple[str, int]]:
        return [(row.name, row.filter_excluded_count) for row in ctrl.spectrum_rows()]

    # No published mask counts as zero exclusions.
    assert excluded() == [("a", 0), ("empty", 0), ("b", 0)]
    # The points at (0.5, 4.5) in both spectra occupy cell (2, 1).
    ctrl.set_selection(
        full_regions(ctrl.state, erased={"a": [(2, 1)], "b": [(2, 1)]}), 0.0
    )
    assert excluded() == [("a", 1), ("empty", 0), ("b", 1)]
    # An opening Filter does not change the published count.
    ctrl.interactive.begin_cross_selection()
    assert excluded() == [("a", 1), ("empty", 0), ("b", 1)]
    # The joint minimum distance alone drops the two midpoint observations.
    ctrl.set_selection(full_regions(ctrl.state), min_distance=0.9)
    assert excluded() == [("a", 1), ("empty", 0), ("b", 1)]
    np.testing.assert_array_equal(ctrl.selected_pointcloud()[0], [0.0, 1.0])
