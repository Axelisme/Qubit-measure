"""Writeback and error contracts at the shared export seam."""

import pytest
from zcu_tools.gui.app.analysis_project.core import ExportTarget
from zcu_tools.gui.app.dispersive import core
from zcu_tools.resources.entry import ResultEntry, snapshot, source_path


def test_export_overwrites_only_dispersive_ext_keys(tmp_path, analysis_entry):
    target = ExportTarget(analysis_entry, "Q1")
    before = snapshot(analysis_entry.parameters())
    output = tmp_path / "out.json"

    for g, bare_rf in [(0.068, 5.35), (0.072, 5.36)]:
        core.export_dispersive_fit(output, g, bare_rf, target=target)

        after = snapshot(analysis_entry.parameters())
        assert after.components["Q1"].model_dump() == {
            **before.components["Q1"].model_dump(),
            "ext": {"best_ro_freq": 5351.0, "g": g, "bare_rf": bare_rf},
        }
        assert after.components["Q2"] == before.components["Q2"]


def test_export_names_committed_global_when_final_output_write_fails(
    tmp_path, analysis_entry, monkeypatch
):
    output = tmp_path / "out.json"
    core.export_dispersive_fit(output, 0.037, 5.23)
    before = output.read_bytes()
    target = ExportTarget(analysis_entry, "Q1")

    def fail_output(path, _document):
        assert path == output
        raise OSError("disk full")

    # An unwritable filesystem that fails only at final write is not portable.
    monkeypatch.setattr(core, "save_dispersive_file", fail_output)
    with pytest.raises(
        OSError,
        match=(
            r"Q1.*global parameters were updated \(ext\.g, ext\.bare_rf\)"
            r".*out\.json.*disk full"
        ),
    ):
        core.export_dispersive_fit(output, 0.068, 5.35, target=target)

    reopened = ResultEntry.open(
        analysis_entry.result_path.name,
        result_root=analysis_entry.result_path.parent,
        database_root=tmp_path / "Database",
    )
    assert snapshot(reopened.parameters()).components["Q1"].model_dump()["ext"] == {
        "best_ro_freq": 5351.0,
        "g": 0.068,
        "bare_rf": 5.35,
    }
    assert output.read_bytes() == before
    assert not reopened.ledger.source_path.exists()


def test_export_without_ext_preserves_both_files(tmp_path, analysis_entry):
    target = ExportTarget(analysis_entry, "Q2")
    global_path = source_path(analysis_entry.parameters())
    before = global_path.read_bytes()
    output = tmp_path / "out.json"
    core.export_dispersive_fit(output, 0.037, 5.23)
    prior_output = output.read_bytes()

    with pytest.raises(ValueError, match=r"Component 'Q2'.*missing.*ext"):
        core.export_dispersive_fit(output, 0.068, 5.35, target=target)

    assert global_path.read_bytes() == before
    assert output.read_bytes() == prior_output
