"""Standalone predictor export through the script-facing contract."""

from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from pydantic import Field
from ruamel.yaml import YAML
from zcu_tools.analysis.fluxdep.flux_frame import (
    DerivedFluxFrame,
    plan_period_writeback,
)
from zcu_tools.gui.app.analysis_project.core import ExportTarget, open_analysis_entry
from zcu_tools.gui.app.fluxdep.core import ComponentExportPlan, export_fluxdep_fit
from zcu_tools.resources import predictor_file
from zcu_tools.resources.entry import ResultEntry, component_registry, snapshot
from zcu_tools.resources.entry.schema import ComponentSchema
from zcu_tools.resources.entry.views import document_value, source_path
from zcu_tools.resources.fluxdep_session_file import FluxdepAlignment, FluxdepSpectrum
from zcu_tools.resources.predictor_file import load_predictor_file

PARAMS = (5.0, 1.2, 0.4)


class SyntheticQubit(ComponentSchema):
    EJ: float = Field(default=3.0, lt=6.0)
    EL: float = 0.2
    tuning: dict[str, float] = Field(default_factory=dict)
    auxiliary: dict[str, float] = Field(default_factory=dict)
    reference: float = -0.3


@pytest.fixture
def target(tmp_path: Path) -> Iterator[ExportTarget]:
    with ExitStack() as cleanup:
        for kind in ("qubit/fluxonium", "qubit/fluxonium/other"):
            component_registry.register(kind, SyntheticQubit)
            cleanup.callback(component_registry.unregister, kind)
        resource = ResultEntry.create(
            "offline", result_root=tmp_path, database_root=tmp_path
        )
        resource.parameters().add_component(
            "Q1", kind="qubit/fluxonium", tuning={"coil": -0.08}
        )
        yield ExportTarget(open_analysis_entry(resource.result_path), "Q1")


def plan_calibration(
    model: ComponentSchema, derived: DerivedFluxFrame
) -> ComponentExportPlan:
    if not isinstance(model, SyntheticQubit):
        raise ValueError("Expected the synthetic qubit schema")
    return ComponentExportPlan(
        {
            f"tuning.{name}": device.period
            for name, device in derived.frame.devices.items()
        },
        ("Synthetic planner warning.",),
    )


def test_export_writes_current_component_and_reports_old_periods_and_both_warning_sources(
    tmp_path: Path, scans: dict[str, FluxdepSpectrum], target: ExportTarget
) -> None:
    # A second handle writes a new old value after the target was selected.
    other = open_analysis_entry(target.entry.result_path)
    with other.parameters().edit() as draft:
        draft.set("Q1.tuning.coil", -0.07)
    local = scans["local sweep"]
    scans["local sweep"] = replace(local, device_snapshot=None)
    path = tmp_path / "predictor.json"
    entry_paths = sorted(other.result_path.rglob("*"))

    receipt = export_fluxdep_fit(
        path, PARAMS, scans, target=target, planner=plan_calibration
    )

    document = snapshot(open_analysis_entry(other.result_path).parameters())
    assert document_value(document, "Q1.EJ") == 5.0
    assert document_value(document, "Q1.EL") == 0.4
    assert document_value(document, "Q1.reference") == -0.3
    with pytest.raises(AttributeError, match="EC"):
        document_value(document, "Q1.EC")
    assert document_value(document, "Q1.tuning") == {"coil": 0.1, "local": 1.0}
    assert sorted(other.result_path.rglob("*")) == entry_paths
    assert receipt.component == "Q1"
    assert receipt.period_changes == {"coil": (-0.07, 0.1), "local": (None, 1.0)}
    assert any("snapshot" in warning for warning in receipt.warnings)
    assert "Synthetic planner warning." in receipt.warnings
    assert load_predictor_file(path).flux.period == {"coil": 0.1, "local": 1.0}


@pytest.mark.parametrize(
    ("failure", "diagnostic"),
    [
        ("planner", "Planner rejected"),
        ("missing planner", "planner"),
        ("global value", "less than 6"),
        ("invalid field", "absent"),
        ("duplicate device", "duplicate.*coil"),
        ("empty path", "path"),
        ("predictor params", "EJ.*finite"),
        ("unit", "coil.*(?:'A'.*'V'|'V'.*'A')"),
        ("no alignment", "aligned spectrum"),
    ],
)
def test_failed_combined_export_does_not_write_either_file(
    tmp_path: Path,
    scans: dict[str, FluxdepSpectrum],
    target: ExportTarget,
    failure: str,
    diagnostic: str,
) -> None:
    predictor_path = tmp_path / "predictor.json"
    predictor_path.write_bytes(b"previous predictor")
    params = PARAMS
    if failure == "predictor params":
        params = (float("inf"), 1.2, 0.4)
    elif failure == "global value":
        params = (7.0, 1.2, 0.4)
    elif failure == "unit":
        scans["local sweep"] = replace(
            scans["local sweep"], device_snapshot={"coil": {"value": 0.0, "unit": "V"}}
        )
    elif failure == "no alignment":
        scans.clear()

    def planner(
        model: ComponentSchema, derived: DerivedFluxFrame
    ) -> ComponentExportPlan:
        if failure == "planner":
            raise ValueError("Planner rejected the frame")
        if failure == "invalid field":
            return ComponentExportPlan({"absent.coil": 0.1}, ())
        if failure == "duplicate device":
            return ComponentExportPlan({"tuning.coil": 0.1, "auxiliary.coil": 0.2}, ())
        if failure == "empty path":
            return ComponentExportPlan({"": 0.1}, ())
        return plan_calibration(model, derived)

    files_before = _file_contents(tmp_path)
    with pytest.raises(ValueError, match=diagnostic):
        export_fluxdep_fit(
            predictor_path,
            params,
            scans,
            target=target,
            planner=None if failure == "missing planner" else planner,
        )
    assert _file_contents(tmp_path) == files_before


def _file_contents(directory: Path) -> dict[Path, bytes]:
    return {p: p.read_bytes() for p in directory.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    ("external_edit", "diagnostic"),
    [
        ("remove component", "does not exist"),
        ("change kind", "changed kind"),
        ("remove global", "parameters.yaml"),
    ],
)
def test_export_rejects_a_target_changed_on_disk_after_selection(
    tmp_path: Path,
    scans: dict[str, FluxdepSpectrum],
    target: ExportTarget,
    external_edit: str,
    diagnostic: str,
) -> None:
    global_path = source_path(target.entry.parameters())
    path = tmp_path / "predictor.json"
    path.write_bytes(b"previous predictor")
    if external_edit == "remove global":
        global_path.unlink()
    else:
        _edit_component_on_disk(global_path, remove=external_edit == "remove component")
    files_before = _file_contents(tmp_path)

    with pytest.raises((ValueError, OSError), match=diagnostic):
        export_fluxdep_fit(path, PARAMS, scans, target=target, planner=plan_calibration)

    assert _file_contents(tmp_path) == files_before


@pytest.mark.parametrize("with_target", [False, True])
@pytest.mark.parametrize("destination", ["missing parent", "directory"])
def test_export_rejects_invalid_destination_up_front(
    tmp_path: Path,
    scans: dict[str, FluxdepSpectrum],
    target: ExportTarget,
    destination: str,
    *,
    with_target: bool,
) -> None:
    path = tmp_path / "missing" / "predictor.json"
    if destination == "directory":
        path = tmp_path / "folder"
        path.mkdir()
    files_before = _file_contents(tmp_path)

    with pytest.raises(ValueError, match="directory"):
        export_fluxdep_fit(
            path,
            PARAMS,
            scans,
            target=target if with_target else None,
            planner=plan_calibration,
        )

    assert _file_contents(tmp_path) == files_before
    assert path.is_dir() == (destination == "directory")


def test_export_rejects_global_as_predictor_destination(
    scans: dict[str, FluxdepSpectrum],
    target: ExportTarget,
) -> None:
    path = source_path(target.entry.parameters())
    original = path.read_bytes()

    with pytest.raises(ValueError, match="global"):
        export_fluxdep_fit(path, PARAMS, scans, target=target, planner=plan_calibration)

    assert path.read_bytes() == original


def _edit_component_on_disk(path: Path, *, remove: bool) -> None:
    yaml = YAML(typ="rt")
    document = yaml.load(path)
    if remove:
        del document["components"]["Q1"]
    else:
        document["components"]["Q1"]["kind"] = "qubit/fluxonium/other"
    yaml.dump(document, path)


def test_predictor_io_failure_reports_that_global_was_updated(
    tmp_path: Path,
    scans: dict[str, FluxdepSpectrum],
    target: ExportTarget,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "predictor.json"
    path.write_bytes(b"previous predictor")

    def disk_full(*_args: object) -> None:
        raise OSError("No space left on device")

    # Replace only the final predictor I/O; no portable fixture can force a late ENOSPC.
    monkeypatch.setattr(predictor_file, "atomic_replace", disk_full)
    with pytest.raises(
        OSError, match="Q1.*global.*updated.*predictor.*not written.*Export"
    ):
        export_fluxdep_fit(path, PARAMS, scans, target=target, planner=plan_calibration)

    current = snapshot(open_analysis_entry(target.entry.result_path).parameters())
    assert document_value(current, "Q1.EJ") == 5.0
    assert path.read_bytes() == b"previous predictor"


@pytest.fixture
def scans() -> dict[str, FluxdepSpectrum]:
    coil = FluxdepSpectrum(
        spec_type="OneTone",
        device="coil",
        unit="A",
        dev_values=np.array([-0.1, 0.1]),
        freqs_ghz=np.array([4.0]),
        signals=np.zeros((2, 1), dtype=complex),
        alignment=FluxdepAlignment(half=0.01, integer=-0.04, period=0.1),
        device_snapshot={
            "coil": {"value": 8.0, "unit": "V"},
            "local": {"value": 0.2, "unit": "V"},
        },
        flux_jump=True,
    )
    local = replace(
        coil,
        device="local",
        unit="a.u.",
        alignment=FluxdepAlignment(half=0.1, integer=-0.4, period=1.0),
        device_snapshot={
            "coil": {"value": 0.0, "unit": "native"},
            "local": {"value": 9.0, "unit": "A"},
        },
        flux_jump=False,
    )
    return {"coil sweep": coil, "local sweep": local}


def test_standalone_export_writes_signed_frame_and_replaces_predictor(
    tmp_path: Path, scans: dict[str, FluxdepSpectrum]
) -> None:
    path = tmp_path / "chosen.json"
    path.write_text("old predictor")

    receipt = export_fluxdep_fit(path, PARAMS, scans)

    predictor = load_predictor_file(path)
    assert predictor.params.to_dict() == dict(
        zip(("EJ", "EC", "EL"), PARAMS, strict=True)
    )
    assert predictor.flux.offset == pytest.approx(0.4)
    assert predictor.flux.period == pytest.approx({"coil": -0.1, "local": 1.0})
    assert predictor.flux.unit == {"coil": "A", "local": "V"}
    assert receipt.savepath == path
    assert receipt.params == PARAMS
    assert receipt.frame == predictor.flux.to_frame()
    assert receipt.spectrums == ("coil sweep", "local sweep")
    assert receipt.component is None
    assert receipt.period_changes == {}
    assert receipt.warnings == ()
    assert list(tmp_path.iterdir()) == [path]


def test_unaligned_flux_jump_changes_frame_without_exporting_its_device(
    tmp_path: Path, scans: dict[str, FluxdepSpectrum]
) -> None:
    coil, local = scans.values()
    jump = replace(coil, device="ignored", alignment=None)
    split = {"coil sweep": coil, "unaligned jump": jump, "local sweep": local}

    receipt = export_fluxdep_fit(tmp_path / "segmented.json", PARAMS, split)

    assert receipt.spectrums == ("coil sweep", "local sweep")
    assert receipt.frame.offset == pytest.approx(0.4)
    assert {name: dev.period for name, dev in receipt.frame.devices.items()} == {
        "coil": 0.1,
        "local": 1.0,
    }
    assert any(
        "coil" in warning and "direction" in warning for warning in receipt.warnings
    )


def test_export_without_prior_periods_keeps_the_selected_ambiguous_directions(
    tmp_path: Path, scans: dict[str, FluxdepSpectrum], target: ExportTarget
) -> None:
    parameters = target.entry.parameters()
    with parameters.edit() as draft:
        draft.set("Q1.tuning", {})

    def plan_tuning(
        model: ComponentSchema, derived: DerivedFluxFrame
    ) -> ComponentExportPlan:
        if not isinstance(model, SyntheticQubit):
            raise ValueError("Expected the synthetic qubit schema")
        plan = plan_period_writeback(model.tuning, derived)
        return ComponentExportPlan(
            {f"tuning.{name}": period for name, period in plan.periods.items()},
            plan.warnings,
        )

    template = scans["coil sweep"]
    segmented = {
        name: replace(
            template,
            device=name,
            unit="V",
            alignment=FluxdepAlignment(half=half, integer=half + 0.5, period=1.0),
            device_snapshot={
                other: {"value": value, "unit": "V"} for other, value in fixed.items()
            },
            flux_jump=True,
        )
        for name, half, fixed in (
            ("A", 0.0, {"B": 0.0, "C": 0.0}),
            ("B", 0.0, {"A": 0.0, "C": 0.0}),
            ("C", -0.3, {"A": 0.2, "B": -0.3}),
        )
    }
    path = tmp_path / "ambiguous.json"

    receipt = export_fluxdep_fit(
        path, PARAMS, segmented, target=target, planner=plan_tuning
    )

    expected = {"A": 1.0, "B": 1.0, "C": -1.0}
    assert load_predictor_file(path).flux.period == expected
    assert document_value(snapshot(parameters), "Q1.tuning") == expected
    assert receipt.period_changes == {
        name: (None, period) for name, period in expected.items()
    }
    assert any(
        "ambiguous direction" in warning.lower()
        and all(repr(name) in warning for name in expected)
        for warning in receipt.warnings
    )


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("invalid", ["unit", "params"])
def test_validation_failure_leaves_destination_and_directory_intact(
    tmp_path: Path, scans: dict[str, FluxdepSpectrum], *, existing: bool, invalid: str
) -> None:
    path = tmp_path / "predictor.json"
    if existing:
        path.write_bytes(b"previous contents")
    params = PARAMS
    if invalid == "unit":
        local = scans["local sweep"]
        scans["local sweep"] = replace(
            local, device_snapshot={"coil": {"value": 0.0, "unit": "V"}}
        )
        message = "coil.*(?:'A'.*'V'|'V'.*'A')"
    else:
        params = (float("inf"), 1.2, 0.4)
        message = "EJ.*finite"

    with pytest.raises(ValueError, match=message):
        export_fluxdep_fit(path, params, scans)

    if existing:
        assert path.read_bytes() == b"previous contents"
    assert list(tmp_path.iterdir()) == ([path] if existing else [])
