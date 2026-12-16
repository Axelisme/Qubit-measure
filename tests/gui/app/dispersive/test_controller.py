"""Tests for the dispersive Controller export contract."""

from __future__ import annotations

import pytest
from zcu_tools.gui.app.analysis_project.core import ExportTarget
from zcu_tools.gui.app.dispersive.controller import Controller
from zcu_tools.gui.app.dispersive.event_bus import EventBus
from zcu_tools.gui.app.dispersive.state import DispersiveState
from zcu_tools.resources.dispersive_file import load_dispersive_file
from zcu_tools.resources.entry import source_path


def test_exports_accepted_fit_without_entry(tmp_path):
    ctrl = Controller(DispersiveState())
    ctrl.set_manual_fit(0.068, 5.35)
    output = tmp_path / "fit.json"

    message = ctrl.export_params(str(output))

    saved = load_dispersive_file(output)
    assert saved.params.require_g() == 0.068
    assert saved.params.bare_rf == 5.35
    assert saved.source is not None
    assert saved.source.run_id is None
    for part in (str(output), "g=0.068", "bare_rf=5.35"):
        assert part in message


def test_export_with_target_preserves_annotations_and_reports_update(
    tmp_path, analysis_entry
):
    ctrl = Controller(DispersiveState())
    ctrl.set_manual_fit(0.068, 5.35)
    output = tmp_path / "fit.json"
    output.write_text(
        '{"format":"zcu.dispersive","version":1,"params":{"g":0.01,'
        '"bare_rf":5.3,"plot_transitions":{"r_f":5.2,"custom":[1,null]}}}',
        encoding="utf-8",
    )
    target = ExportTarget(analysis_entry, "Q1")

    message = ctrl.export_params(str(output), target)

    saved = load_dispersive_file(output)
    assert saved.params.require_g() == 0.068
    assert saved.params.bare_rf == 5.35
    assert saved.params.plot_transitions.model_dump() == {
        "r_f": 5.2,
        "custom": [1, None],
    }
    assert message == (
        f"Wrote {output} (g=0.068 GHz, bare_rf=5.35 GHz). "
        "Component 'Q1' global: Updated ext.g, ext.bare_rf."
    )


def test_invalid_output_and_global_destination_leave_both_files_unchanged(
    tmp_path, analysis_entry
):
    ctrl = Controller(DispersiveState())
    ctrl.set_manual_fit(0.068, 5.35)
    target = ExportTarget(analysis_entry, "Q1")
    global_path = source_path(target.entry.parameters())
    before = global_path.read_bytes()
    output = tmp_path / "unrelated.json"
    output.write_text('{"unrelated":true}', encoding="utf-8")

    for path, reason in [
        (output, "Cannot read existing output"),
        (global_path, "global parameters file"),
        (tmp_path / "missing" / "fit.json", "parent directory"),
        (tmp_path, "path is a directory"),
    ]:
        with pytest.raises(ValueError, match=reason):
            ctrl.export_params(str(path), target)
        assert global_path.read_bytes() == before
    assert output.read_text(encoding="utf-8") == '{"unrelated":true}'


def test_controller_exposes_state_and_bus():
    state = DispersiveState()
    ctrl = Controller(state)
    assert ctrl.state is state
    assert isinstance(ctrl.bus, EventBus)
