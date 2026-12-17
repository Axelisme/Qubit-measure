"""Spectrum editing through the Controller and the v3 work contract."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.state import FluxDepState
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError

from tests.gui.app.fluxdep._interactive_runtime import InteractiveQueue
from tests.gui.app.fluxdep._regions import full_regions


def test_device_and_order_edits_keep_the_fit_and_round_trip(
    cross_controller, tmp_path: Path
):
    ctrl = cross_controller
    ctrl.state.set_fit_result((5.0, 1.0, 0.5))
    ctrl.set_active_spectrum("b")
    ctrl.set_flux_jump("b", flux_jump=True)
    path = ctrl.save_session(str(tmp_path / "work.hdf5"))

    with pytest.raises(InvalidInputError):
        ctrl.set_device("b", " \t ")
    with pytest.raises(InvalidInputError):
        ctrl.move_spectrum("b", 3)
    assert not ctrl.has_unsaved_changes

    ctrl.set_device("b", "  local_coil  ")
    assert ctrl.has_unsaved_changes
    assert ctrl.state.fit_stale_reasons == []
    ctrl.save_session(path, replace=True)

    ctrl.move_spectrum("b", 0)
    assert ctrl.has_unsaved_changes
    assert ctrl.state.active_spectrum == "b"
    assert ctrl.state.fit_stale_reasons == []
    ctrl.save_session(path, replace=True)

    ctrl.remove_spectrum("empty")
    assert ctrl.has_unsaved_changes
    assert "spectrum collection changed" in ctrl.state.fit_stale_reasons
    ctrl.save_session(path, replace=True)

    reopened = Controller(FluxDepState())
    reopened.open_session(path)
    assert reopened.list_spectrums() == ["b", "a"]
    entry = reopened.state.get_spectrum("b")
    assert entry.device == "local_coil"
    assert entry.flux_jump


def test_type_change_discards_picker_work_but_preserves_published_alignment(
    cross_controller, tmp_path: Path
):
    ctrl = cross_controller
    ctrl.link_alignment("b", "a")
    regions = full_regions(ctrl.state, erased={"a": [(0, 0)]})
    ctrl.set_selection(regions, 0.0)
    ctrl.state.set_fit_result((5.0, 1.0, 0.5))
    lines = ctrl.interactive.begin_line_pick("a")
    sample = ctrl.interactive.begin_twotone_pick("a")
    queue = InteractiveQueue()
    lines.plugin.bind_background(queue.submit)
    before = lines.plugin.start_alignment(lines.session)
    path = ctrl.save_session(str(tmp_path / "work.hdf5"))

    ctrl.set_spec_type("a", "OneTone")

    assert ctrl.has_unsaved_changes
    assert ctrl.state.fit_stale_reasons == ["points of a changed"]
    row = ctrl.spectrum_rows()[0]
    assert (row.spec_type, row.stage, row.point_count) == ("OneTone", "aligned", 0)
    assert ctrl.interactive.inspect("a") is None
    with pytest.raises(FailedPreconditionError):
        sample.session.ensure_input_open()

    # This late result would publish different lines if the old Align input were live.
    queue.jobs.pop().on_done(replace(before, flux_half=0.2, flux_int=0.7))
    entry = ctrl.state.get_spectrum("a")
    assert (entry.flux_half, entry.flux_int) == (0.5, 1.0)
    assert ctrl.state.get_spectrum("b").alignment_source == "a"
    np.testing.assert_array_equal(entry.region_mask, regions["a"])

    ctrl.save_session(path, replace=True)
    reopened = Controller(FluxDepState())
    reopened.open_session(path)
    assert reopened.state.get_spectrum("a").spec_type == "OneTone"
    ctrl.set_spec_type("a", "TwoTone")
    assert ctrl.spectrum_rows()[0].point_count == 0
    restored = ctrl.state.get_spectrum("a")
    assert restored.twotone_state is None
    assert restored.onetone_state is None
    assert restored.saved_onetone is None
