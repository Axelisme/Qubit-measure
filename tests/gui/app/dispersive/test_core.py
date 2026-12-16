"""Failure and partial-commit contracts at the shared export seam."""

import pytest
from zcu_tools.gui.app.analysis_project.core import ExportTarget
from zcu_tools.gui.app.dispersive import core
from zcu_tools.resources.dispersive_file import load_dispersive_file
from zcu_tools.resources.entry import ResultEntry, snapshot, source_path


def test_export_names_committed_global_when_final_output_write_fails(
    tmp_path, analysis_entry, monkeypatch
):
    output = tmp_path / "out.json"
    core.export_dispersive_fit(output, 0.037, 5.23)
    before = output.read_bytes()
    target = ExportTarget(analysis_entry, "q2")

    def fail_output(path, _document):
        assert path == output
        raise OSError("disk full")

    # An unwritable filesystem that fails only at final write is not portable.
    monkeypatch.setattr(core, "save_dispersive_file", fail_output)
    with pytest.raises(
        OSError, match=r"q2.*global parameters were updated.*out.json.*disk full"
    ):
        core.export_dispersive_fit(output, 0.068, 5.35, target=target)

    reopened = ResultEntry.open(
        analysis_entry.result_path.name,
        result_root=analysis_entry.result_path.parent,
        database_root=tmp_path / "Database",
    )
    assert snapshot(reopened.parameters()).components["q2"].model_dump()["g"] == 0.068
    assert output.read_bytes() == before
    assert not reopened.ledger.source_path.exists()


def test_export_with_no_declared_fields_writes_only_output(tmp_path, analysis_entry):
    target = ExportTarget(analysis_entry, "q1")
    global_path = source_path(analysis_entry.parameters())
    before = global_path.read_bytes()
    output = tmp_path / "out.json"

    core.export_dispersive_fit(output, 0.068, 5.35, target=target)

    assert load_dispersive_file(output).params.require_g() == 0.068
    assert global_path.read_bytes() == before


def test_invalid_global_change_preserves_existing_output(tmp_path, analysis_entry):
    target = ExportTarget(analysis_entry, "q2")
    global_path = source_path(analysis_entry.parameters())
    before = global_path.read_bytes()
    output = tmp_path / "out.json"
    core.export_dispersive_fit(output, 0.037, 5.23)
    prior_output = output.read_bytes()

    with pytest.raises(ValueError, match="greater than"):
        core.export_dispersive_fit(output, -0.068, 5.35, target=target)

    assert global_path.read_bytes() == before
    assert output.read_bytes() == prior_output
