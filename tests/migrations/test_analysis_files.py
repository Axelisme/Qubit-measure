"""The converter writes files that the current readers accept, only when told to."""

import json
from pathlib import Path

import pytest
from zcu_tools.resources.dispersive_file import load_dispersive_file
from zcu_tools.resources.predictor_file import load_predictor_file

from migrations.analysis_files import main

DEVICE = ["--device", "bias_device=A"]
FLUXDEP_FIT = {
    "params": {"EJ": 4.0, "EC": 1, "EL": 0.9},
    "flux_half": 1.5e-3,
    "flux_int": 5.5e-3,
    "flux_period": 8e-3,
    "plot_transitions": {},
    "timestamp": "2026-05-01T00:00:00Z",
}
PARAMS = {
    "schema_version": 1,
    "name": "Q12_2D[7]/Q4",
    "project": {"chip_name": "Q12_2D[7]", "qubit_name": "Q4"},
    "fluxdep_fit": FLUXDEP_FIT,
    "dispersive": {"g": 0.07, "bare_rf": 5.9, "timestamp": "yesterday"},
    "t1_curve_fit": {
        "params": {"Q_cap": 4e5, "Temp": 0.06},
        "stderr": {"Q_cap": 1e4, "Temp": None},
        "fixed": ["Temp"],
        "free": ["Q_cap"],
        "cost": 1.0,
    },
}
T1_V2 = {
    "format": "zcu.t1-curve",
    "version": 2,
    "params": {"Q_cap": 4e5, "Temp": 0.06},
    "stderr": {"Q_cap": 1e4, "Temp": None},
    "fixed": ["Temp"],
}


@pytest.fixture
def entry(tmp_path: Path) -> Path:
    path = tmp_path / "entry"
    path.mkdir()
    return path


def _write(path: Path, *documents: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(document) + "\n" for document in documents))
    return path


def _files(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()
    }


def _convert(entry: Path, *options: str) -> int:
    backup = entry.parent / "backup"
    return main([str(entry), "--component", "Q4", "--backup", str(backup), *options])


def test_params_json_becomes_the_files_the_guis_export(
    entry: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    params = _write(tmp_path / "params.json", PARAMS)
    original = params.read_bytes()

    assert _convert(entry, "--params", str(params), *DEVICE) == 0

    predictor = load_predictor_file(entry / "analysis/predictors/Q4.json")
    assert predictor.params.build_predictor().params == (4.0, 1.0, 0.9)
    assert predictor.flux.to_dict() == {
        "offset": pytest.approx(0.5 - 1.5 / 8),
        "period": {"bias_device": 8e-3},
        "unit": {"bias_device": "A"},
    }
    assert predictor.source is not None
    assert predictor.source.created_at == "2026-05-01T00:00:00Z"
    dispersive = load_dispersive_file(entry / "analysis/dispersive/Q4.json")
    assert (dispersive.params.require_g(), dispersive.params.bare_rf) == (0.07, 5.9)
    assert dispersive.source is not None
    assert dispersive.source.created_at is None
    assert json.loads((entry / "analysis/t1_curve/Q4.json").read_text()) == T1_V2
    assert params.read_bytes() == original
    assert "ADR-0071" in capsys.readouterr().out


def test_existing_files_are_kept_and_a_rerun_changes_nothing(
    entry: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    params = _write(tmp_path / "params.json", PARAMS)
    newer = _write(entry / "analysis/dispersive/Q4.json", {"newer": True})
    kept = newer.read_bytes()

    assert _convert(entry, "--params", str(params), *DEVICE) == 0
    after = _files(entry)
    assert newer.read_bytes() == kept
    capsys.readouterr()

    assert _convert(entry, "--params", str(params), *DEVICE) == 0
    assert _files(entry) == after
    report = capsys.readouterr().out
    assert "converted" not in report
    assert report.count("skipped") == 4


def test_preview_reports_each_item_without_writing(
    entry: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    params = _write(tmp_path / "params.json", PARAMS)
    old = {"source": "workflow:a", "t1": {"us": 1.0}}
    _write(entry / "samples/Q4.jsonl", old)
    before = _files(tmp_path)

    options = [str(entry), "--component", "Q4", "--params", str(params), *DEVICE]
    assert main(options) == 0

    assert _files(tmp_path) == before
    assert capsys.readouterr().out.count("convertible") == 4


def test_annotations_and_unknown_sections_are_listed(
    entry: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fit = {**FLUXDEP_FIT, "plot_transitions": {"r_f": 5.2}}
    params = _write(
        tmp_path / "params.json", {"fluxdep_fit": fit, "notes": ["checked"]}
    )

    assert _convert(entry, "--params", str(params), *DEVICE) == 0

    report = capsys.readouterr().out
    assert "kept: fluxdep_fit.plot_transitions" in report
    assert '{"r_f": 5.2}' in report
    assert "kept: notes" in report


@pytest.mark.parametrize(
    ("section", "value", "options", "reason"),
    [
        ("fluxdep_fit", FLUXDEP_FIT, [], "--device"),
        ("dispersive", {"g": 0.07}, DEVICE, "bare_rf"),
        ("t1_curve_fit", {"params": {"Q_cap": None}}, DEVICE, "Q_cap"),
        ("t1_curve_fit", {"params": {"Q_cap": 4e5}}, DEVICE, "Temp"),
        ("t1_curve_fit", {"params": {"Temp": 0.06}}, DEVICE, "mechanism"),
    ],
)
def test_one_unusable_section_does_not_stop_the_others(
    entry: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    section: str,
    value: object,
    options: list[str],
    reason: str,
) -> None:
    params = _write(tmp_path / "params.json", {**PARAMS, section: value})

    assert _convert(entry, "--params", str(params), *options) == 1

    report = capsys.readouterr().out
    assert f"failed: {section}" in report
    assert reason in report
    assert report.count("converted: ") == 2


def test_version_1_t1_file_is_upgraded_and_backed_up(entry: Path) -> None:
    path = _write(
        entry / "analysis/t1_curve/Q4.json",
        {
            "format": "zcu.t1-curve",
            "version": 1,
            "params": PARAMS["t1_curve_fit"],
            "source": {"run_id": None, "created_at": None},
        },
    )
    original = path.read_bytes()
    neighbour = _write(entry / "analysis/t1_curve/Q4.json.new", "someone else's file")
    kept = neighbour.read_bytes()

    assert _convert(entry) == 0

    assert json.loads(path.read_text()) == T1_V2
    assert neighbour.read_bytes() == kept
    assert (entry.parent / "backup/analysis/t1_curve/Q4.json").read_bytes() == original


def test_workflow_rows_get_single_run_columns_and_others_keep_their_bytes(
    entry: Path,
) -> None:
    diagnostics = {"status": "accepted", "reason": None, "models": [{"name": "exp"}]}
    coherence = {
        "run_id": "flux/0",
        "source": "workflow:abc",
        "flux": {"device": "bias", "value": 1e-3, "unit": "A"},
        "frequency": {"status": "accepted", "freq_mhz": 4000.0, "err_mhz": 0.1},
        "t1": {**diagnostics, "us": 20.0, "err_us": 1.0},
        "t2ramsey": {**diagnostics, "us": 5.0, "err_us": 0.5},
        "t2echo": {**diagnostics, "us": None, "err_us": None},
    }
    single = {"run_id": "single", "flux": 0.5, "t1_us": 30.0, "t1_err_us": 2.0}
    noted = {"run_id": "mine", "source": "manual", "t1": {"us": 30.0}}
    path = _write(entry / "samples/Q4.jsonl", single, noted, coherence)
    others = path.read_bytes().splitlines()[:2]

    assert _convert(entry) == 0

    *kept, last = path.read_bytes().splitlines()
    assert kept == others
    assert json.loads(last) == {
        "run_id": "flux/0",
        "source": "workflow:abc",
        "flux_setpoint": coherence["flux"],
        "freq_mhz": 4000.0,
        "freq_err_mhz": 0.1,
        "frequency": {"status": "accepted"},
        "t1_us": 20.0,
        "t1_err_us": 1.0,
        "t1": diagnostics,
        "t2r_us": 5.0,
        "t2r_err_us": 0.5,
        "t2ramsey": diagnostics,
        "t2e_us": None,
        "t2e_err_us": None,
        "t2echo": diagnostics,
    }


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        ('{"run_id": "b", "t1": \n', "line 2"),
        ('{"source": "workflow:b", "t1": {"us": 1.0}, "t1_us": 2.0}\n', "line 2: both"),
        ('{"run_id": "b", "t1_us": 2.0}', "line 2: incomplete tail"),
    ],
)
def test_unreadable_sample_leaves_the_whole_file(
    entry: Path, capsys: pytest.CaptureFixture[str], line: str, reason: str
) -> None:
    path = _write(entry / "samples/Q4.jsonl", {"source": "workflow:a", "t1": {"us": 1}})
    path.write_text(path.read_text() + line)
    before = path.read_bytes()

    assert _convert(entry) == 1

    assert path.read_bytes() == before
    assert reason in capsys.readouterr().out


def test_a_different_backup_is_never_overwritten(entry: Path) -> None:
    old = {"source": "workflow:a", "t1": {"us": 1.0}}
    path = _write(entry / "samples/Q4.jsonl", old)
    before = path.read_bytes()
    kept = _write(entry.parent / "backup/samples/Q4.jsonl", {"other": 1})
    earlier = kept.read_bytes()

    assert _convert(entry) == 1

    assert (path.read_bytes(), kept.read_bytes()) == (before, earlier)


def test_an_entry_with_old_folders_is_refused(entry: Path, tmp_path: Path) -> None:
    newer = _write(entry / "dispersive/Q4.json", {"newer": True})
    params = _write(tmp_path / "params.json", PARAMS)

    with pytest.raises(ValueError, match="entry_layout"):
        _convert(entry, "--params", str(params))

    assert _files(entry) == {"dispersive/Q4.json": newer.read_bytes()}


def test_backup_inside_the_entry_is_refused(entry: Path) -> None:
    with pytest.raises(ValueError, match="outside"):
        main([str(entry), "--component", "Q4", "--backup", str(entry / "backup")])


def test_a_component_name_cannot_leave_the_entry_folders(entry: Path) -> None:
    outside = _write(
        entry / "records/Q4.jsonl", {"source": "workflow:a", "t1": {"us": 1}}
    )
    (entry / "samples").mkdir()
    before = outside.read_bytes()

    with pytest.raises(ValueError, match="single path component"):
        main([str(entry), "--component", "../Q4", "--backup", str(entry.parent / "b")])

    assert outside.read_bytes() == before
