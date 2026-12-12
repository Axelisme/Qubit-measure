"""Script-facing fluxdep export uses a synthetic entry and lab policy."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from zcu_tools.analysis.flux import ComponentFluxContext, DevicePeriod, FluxFrame
from zcu_tools.analysis.fluxdep.models import PointsData, SpectrumResult
from zcu_tools.gui.app.fluxdep import core
from zcu_tools.resources.entry import ResultEntry, component_registry, snapshot
from zcu_tools.resources.entry.schema import ComponentSchema
from zcu_tools.resources.predictor_file import load_predictor_file

from tests.gui.app.fluxdep._components import SyntheticFluxonium, skip_calibration

PARAMS = (5.0, 1.2, 0.4)


class ScriptFluxonium(SyntheticFluxonium):
    """Synthetic component with a lab-owned scalar calibration."""

    kind: str = "qubit/fluxonium/script"
    calibration: float = 0.0


@pytest.fixture
def export_entry(fluxonium_entry: ResultEntry) -> Iterator[ResultEntry]:
    component_registry.register("qubit/fluxonium/script", ScriptFluxonium)
    try:
        fluxonium_entry.parameters().add_component(
            "Qfit", kind="qubit/fluxonium/script"
        )
        yield fluxonium_entry
    finally:
        component_registry.unregister("qubit/fluxonium/script")


@pytest.fixture
def aligned() -> SpectrumResult:
    return SpectrumResult(
        offset=0.875,
        period=-2.0,
        device="swept",
        unit="A",
        spectrum={
            "dev_values": np.array([0.75]),
            "fluxs": np.array([0.5]),
            "freqs": np.array([5.0]),
            "signals": np.array([[1.0 + 0.0j]]),
        },
        points=PointsData(dev_values=np.empty(0), fluxs=np.empty(0), freqs=np.empty(0)),
        device_snapshot={"coil": {"value": 1.0, "unit": "V"}},
    )


def plan(_model: ComponentSchema, spectrum: SpectrumResult) -> core.ComponentExportPlan:
    return core.ComponentExportPlan(
        {"calibration": spectrum["period"]},
        core.FluxWritebackReceipt("written", "swept", None),
    )


def project_context(_model: ComponentSchema) -> ComponentFluxContext:
    return ComponentFluxContext(
        FluxFrame(
            0.2, {"swept": DevicePeriod(-8.0, "A"), "coil": DevicePeriod(-4.0, "V")}
        ),
        "coil",
        {"swept": "A", "coil": "V"},
    )


def test_script_export_writes_predictor_global_values_and_ledger(
    export_entry: ResultEntry, aligned: SpectrumResult
) -> None:
    receipt = core.export_fluxdep_fit(
        export_entry,
        "Qfit",
        PARAMS,
        "scan.hdf5",
        aligned,
        planner=plan,
        flux_context_provider=project_context,
    )

    assert receipt.savepath is not None
    assert receipt.savepath == str(export_entry.predictors_path / "Qfit.json")
    predictor = load_predictor_file(Path(receipt.savepath))
    assert predictor.params.to_dict() == {"EJ": 5.0, "EC": 1.2, "EL": 0.4}
    assert predictor.flux.to_dict() == {
        "offset": pytest.approx(0.375),
        "period": {"swept": 2.0, "coil": -4.0},
        "unit": {"swept": "A", "coil": "V"},
    }
    assert predictor.source is not None and predictor.source.run_id is None
    model = snapshot(export_entry.parameters()).components["Qfit"].model_dump()
    assert (model["EJ"], model["EC"], model["EL"], model["calibration"]) == (
        5.0,
        1.2,
        0.4,
        -2.0,
    )
    assert (receipt.component, receipt.alignment_from, receipt.params) == (
        "Qfit",
        "scan.hdf5",
        PARAMS,
    )
    assert receipt.flux_writeback == core.FluxWritebackReceipt("written", "swept", None)
    assert receipt.predictor_writeback == core.FluxWritebackReceipt(
        "written", "swept", None
    )
    event = export_entry.ledger.get(receipt.analysis_id).event
    assert event.kind == "analyzed"
    assert event.payload.model_dump() == {
        "analysis_kind": "fluxdep",
        "run_ids": (),
        "summary": {
            "component": "Qfit",
            "predictor": receipt.savepath,
            "EJ": 5.0,
            "EC": 1.2,
            "EL": 0.4,
            "alignment_from": "scan.hdf5",
        },
    }


@pytest.mark.parametrize(
    "reason", ["uncalibrated", "not in component flux periods", "No device snapshot"]
)
def test_script_export_skips_predictor_but_writes_global_values_and_ledger(
    export_entry: ResultEntry, aligned: SpectrumResult, reason: str
) -> None:
    provider = project_context
    if reason == "uncalibrated":

        def provider(_model: ComponentSchema) -> ComponentFluxContext:
            return ComponentFluxContext(None, "swept", {"swept": "A"})
    elif reason == "not in component flux periods":
        aligned["device"] = "external"
    else:
        del aligned["device_snapshot"]

    receipt = core.export_fluxdep_fit(
        export_entry,
        "Qfit",
        PARAMS,
        "scan.hdf5",
        aligned,
        planner=plan,
        flux_context_provider=provider,
    )

    assert receipt.savepath is None
    assert receipt.predictor_writeback.status == "skipped"
    assert receipt.predictor_writeback.device == aligned["device"]
    assert receipt.predictor_writeback.reason is not None
    assert reason in receipt.predictor_writeback.reason
    assert receipt.flux_writeback.status == "written"
    assert not list(export_entry.predictors_path.glob("*.json"))
    model = snapshot(export_entry.parameters()).components["Qfit"].model_dump()
    assert (model["EJ"], model["EC"], model["EL"], model["calibration"]) == (
        5.0,
        1.2,
        0.4,
        -2.0,
    )
    event = export_entry.ledger.get(receipt.analysis_id).event
    assert event.kind == "analyzed"
    assert event.payload.model_dump()["summary"]["predictor"] is None


def test_failed_global_write_keeps_predictor_but_does_not_append_ledger(
    export_entry: ResultEntry, aligned: SpectrumResult
) -> None:
    def invalid_plan(
        _model: ComponentSchema, _spectrum: SpectrumResult
    ) -> core.ComponentExportPlan:
        return core.ComponentExportPlan(
            {"not_declared": 1.0}, core.FluxWritebackReceipt("written", "swept", None)
        )

    with pytest.raises((KeyError, ValueError), match="not_declared"):
        core.export_fluxdep_fit(
            export_entry,
            "Qfit",
            PARAMS,
            "scan.hdf5",
            aligned,
            planner=invalid_plan,
            flux_context_provider=project_context,
        )

    predictor = load_predictor_file(export_entry.predictors_path / "Qfit.json")
    assert predictor.params.to_dict() == {"EJ": 5.0, "EC": 1.2, "EL": 0.4}
    assert (
        snapshot(export_entry.parameters()).components["Qfit"].model_dump()["EJ"]
        is None
    )
    assert export_entry.ledger.read_events_snapshot() == ()


def entry_files(entry: ResultEntry) -> dict[Path, bytes]:
    return {
        path.relative_to(entry.result_path): path.read_bytes()
        for path in entry.result_path.rglob("*")
        if path.is_file()
    }


def test_script_export_rejects_planned_device_unit_mismatch_before_writes(
    export_entry: ResultEntry, aligned: SpectrumResult
) -> None:
    aligned["device"] = "coil"
    aligned["unit"] = "V"
    before = entry_files(export_entry)

    with pytest.raises(ValueError, match="swept.*V.*A"):
        core.export_fluxdep_fit(
            export_entry,
            "Qfit",
            PARAMS,
            "scan.hdf5",
            aligned,
            planner=plan,
            flux_context_provider=project_context,
        )

    assert entry_files(export_entry) == before


@pytest.mark.parametrize("axis_unit", ["A", "V"])
def test_script_unit_check_uses_planned_device_without_writes(
    export_entry: ResultEntry, aligned: SpectrumResult, axis_unit: str
) -> None:
    aligned["device"] = "coil"
    aligned["unit"] = axis_unit
    before = entry_files(export_entry)

    if axis_unit == "V":
        with pytest.raises(ValueError, match="swept.*V.*A"):
            core.require_export_unit(
                export_entry,
                "Qfit",
                aligned,
                planner=plan,
                flux_context_provider=project_context,
            )
    else:
        core.require_export_unit(
            export_entry,
            "Qfit",
            aligned,
            planner=plan,
            flux_context_provider=project_context,
        )

    assert entry_files(export_entry) == before


class OtherComponent(ComponentSchema):
    """A registered component outside the fluxonium family."""

    kind: str = "synthetic/other"


@pytest.fixture
def entry_with_other(export_entry: ResultEntry) -> Iterator[ResultEntry]:
    component_registry.register("synthetic/other", OtherComponent)
    try:
        export_entry.parameters().add_component("Other", kind="synthetic/other")
        yield export_entry
    finally:
        component_registry.unregister("synthetic/other")


@pytest.mark.parametrize(
    ("component", "diagnostic"),
    [("Missing", "does not exist"), ("Other", "not fluxonium")],
)
@pytest.mark.parametrize("operation", ["preflight", "export"])
def test_script_rejects_invalid_component_before_planning_or_writing(
    entry_with_other: ResultEntry,
    aligned: SpectrumResult,
    component: str,
    diagnostic: str,
    operation: str,
) -> None:
    def unexpected_plan(
        _model: ComponentSchema, _spectrum: SpectrumResult
    ) -> core.ComponentExportPlan:
        pytest.fail("invalid component reached the planner")

    entry = entry_with_other
    before = entry_files(entry)
    error = f"{component}.*{diagnostic}"
    if operation == "export":
        with pytest.raises(ValueError, match=error):
            core.export_fluxdep_fit(
                entry,
                component,
                PARAMS,
                "scan.hdf5",
                aligned,
                planner=unexpected_plan,
                flux_context_provider=project_context,
            )
    else:
        with pytest.raises(ValueError, match=error):
            core.require_export_unit(
                entry,
                component,
                aligned,
                planner=unexpected_plan,
                flux_context_provider=project_context,
            )

    assert entry_files(entry) == before


def test_script_unit_check_without_provider_only_rejects_written_plan(
    export_entry: ResultEntry, aligned: SpectrumResult
) -> None:
    before = entry_files(export_entry)
    core.require_export_unit(
        export_entry,
        "Qfit",
        aligned,
        planner=skip_calibration,
        flux_context_provider=None,
    )
    with pytest.raises(
        ValueError, match="No component flux provider configured"
    ) as error:
        core.require_export_unit(
            export_entry,
            "Qfit",
            aligned,
            planner=plan,
            flux_context_provider=None,
        )
    assert str(error.value) == (
        "No component flux provider configured for component 'Qfit' (kind 'qubit/fluxonium/script')"
    )
    assert entry_files(export_entry) == before


def test_script_export_without_provider_calls_planner_but_writes_nothing(
    export_entry: ResultEntry, aligned: SpectrumResult
) -> None:
    calls: list[str] = []

    def plan_skip(
        model: ComponentSchema, spectrum: SpectrumResult
    ) -> core.ComponentExportPlan:
        calls.append(model.kind)
        return skip_calibration(model, spectrum)

    before = entry_files(export_entry)
    with pytest.raises(
        ValueError, match="No component flux provider configured"
    ) as error:
        core.export_fluxdep_fit(
            export_entry,
            "Qfit",
            PARAMS,
            "scan.hdf5",
            aligned,
            planner=plan_skip,
            flux_context_provider=None,
        )

    assert calls == ["qubit/fluxonium/script"]
    assert str(error.value) == (
        "No component flux provider configured for component 'Qfit' (kind 'qubit/fluxonium/script')"
    )
    assert entry_files(export_entry) == before
