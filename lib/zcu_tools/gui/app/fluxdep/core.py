"""Flux-dependence helpers independent of GUI state (ADR-0072)."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal

from zcu_tools.analysis.flux import (
    ComponentFluxContext,
    DevicePeriod,
    offset_for_flux,
    require_matching_device_unit,
)
from zcu_tools.analysis.fluxdep.models import (
    SpectrumResult,
    spectrum_device_value_at_flux,
)
from zcu_tools.gui.app.analysis_project.core import fluxonium_components
from zcu_tools.resources.entry import ResultEntry, snapshot
from zcu_tools.resources.entry.schema import ComponentSchema, ParameterDocument
from zcu_tools.resources.predictor_file import (
    PredictorFile,
    PredictorFlux,
    PredictorSource,
    save_predictor_file,
)
from zcu_tools.simulate.fluxonium.predict import FluxoniumParams

ComponentFluxProvider = Callable[[ComponentSchema], ComponentFluxContext]


def _component_model(
    document: ParameterDocument, component: str, entry_name: str
) -> ComponentSchema:
    model = document.components.get(component)
    if model is None:
        raise ValueError(
            f"Component {component!r} does not exist in entry {entry_name!r}"
        )
    return model


def component_flux_context(
    entry: ResultEntry, component: str, provider: ComponentFluxProvider | None
) -> ComponentFluxContext:
    """Read the named global component from entry and call the injected provider.

    The provider interprets the schema; this helper does not filter by kind.
    An unknown component raises ValueError before the provider is called.
    Missing/rejecting providers raise ValueError identifying both component
    and kind. An uncalibrated offset remains frame=None.
    """
    model = _component_model(
        snapshot(entry.parameters()), component, entry.result_path.name
    )
    identity = f"component {component!r} (kind {model.kind!r})"
    if provider is None:
        raise ValueError(f"No component flux provider configured for {identity}")
    try:
        return provider(model)
    except ValueError as error:
        raise ValueError(f"Flux provider rejected {identity}: {error}") from error


@dataclass(frozen=True)
class FluxWritebackReceipt:
    """Independent outcome for component calibration or dataset predictor export.

    status is 'written' when the component plan supplies calibration fields or
    the dataset predictor is written, otherwise 'skipped'. Each outcome has its
    own receipt. device names the calibrated or scanned instrument, or the
    intended instrument when known for 'skipped'. reason is None for 'written';
    'skipped' requires a nonblank explanation and the next operator action.
    Invalid status/field combinations raise ValueError at construction.
    """

    status: Literal["written", "skipped"]
    device: str | None
    reason: str | None

    def __post_init__(self) -> None:
        if self.status == "written":
            if (
                self.device is None
                or not self.device.strip()
                or self.reason is not None
            ):
                raise ValueError("written requires a device and no skip reason")
        elif self.status != "skipped" or self.reason is None or not self.reason.strip():
            raise ValueError("skipped requires a reason and next operator action")


@dataclass(frozen=True)
class ComponentExportPlan:
    """Calibration writes and outcome produced without I/O by the lab planner.

    fields maps component-relative dotted scalar paths to native numeric values.
    It excludes the fit's EJ/EC/EL, which the exporter writes when declared.
    flux_writeback explains whether calibration fields are supplied or skipped.
    The planner receives a detached ComponentSchema and an aligned spectrum
    with its native device, unit and affine mapping. Alignment and processed
    restore may call it before fitting to check the written device's unit.
    Planning must not write files, require fit results or infer missing device
    identities or contemporaneous instrument values. Invalid calibration raises
    ValueError before export.
    """

    fields: Mapping[str, float]
    flux_writeback: FluxWritebackReceipt


ExportPlanner = Callable[[ComponentSchema, SpectrumResult], ComponentExportPlan]


@dataclass(frozen=True)
class FitExportReceipt:
    """Receipt for one completed fit export.

    savepath names the predictor file written, or is None when skipped.
    params is (EJ, EC, EL) in GHz. alignment_from names the source spectrum.
    component identifies the global target; analysis_id identifies the appended
    ledger entry. flux_writeback and predictor_writeback report independent
    outcomes for component calibration and dataset predictor, respectively.
    """

    savepath: str | None
    params: tuple[float, float, float]
    alignment_from: str
    component: str
    analysis_id: str
    flux_writeback: FluxWritebackReceipt
    predictor_writeback: FluxWritebackReceipt


def _export_component(entry: ResultEntry, component: str) -> ComponentSchema:
    document = snapshot(entry.parameters())
    model = _component_model(document, component, entry.result_path.name)
    if component not in fluxonium_components(document):
        raise ValueError(
            f"Component {component!r} (kind {model.kind!r}) is not fluxonium"
        )
    return model


def require_export_unit(
    entry: ResultEntry,
    component: str,
    spectrum: SpectrumResult,
    *,
    planner: ExportPlanner,
    flux_context_provider: ComponentFluxProvider | None,
) -> None:
    """Check the axis unit against the planner's written calibration device.

    Plan from the aligned spectrum and detached global component. A skipped
    plan imposes no restriction and does not query the provider. A written
    plan with no provider raises ValueError. Missing units mean native.
    A mismatch raises ValueError naming the device and both units. There is no
    fit, conversion or file write. An unknown or non-fluxonium component raises
    ValueError before planning.
    """
    model = _export_component(entry, component)
    receipt = planner(model, spectrum).flux_writeback
    if receipt.status == "written":
        context = component_flux_context(entry, component, flux_context_provider)
        _require_planned_device_unit(receipt, spectrum["unit"], context)


def _require_planned_device_unit(
    receipt: FluxWritebackReceipt, axis_unit: str, context: ComponentFluxContext
) -> None:
    if receipt.status == "written" and receipt.device is not None:
        require_matching_device_unit(
            receipt.device, axis_unit, context.units.get(receipt.device)
        )


def _predictor_flux(
    context: ComponentFluxContext, aligned: SpectrumResult
) -> tuple[PredictorFlux | None, FluxWritebackReceipt]:
    device = aligned["device"]
    frame = context.frame
    if frame is None:
        return None, FluxWritebackReceipt(
            "skipped",
            device,
            "Component offset is uncalibrated. Calibrate the component before exporting a predictor.",
        )
    if device not in frame.devices:
        return None, FluxWritebackReceipt(
            "skipped",
            device,
            f"Spectrum device {device!r} is not in component flux periods. "
            "Load a spectrum with the matching device identity.",
        )
    if "device_snapshot" not in aligned and len(frame.devices) != 1:
        return None, FluxWritebackReceipt(
            "skipped",
            device,
            "No device snapshot for a multi-device component. Load native data with an acquisition snapshot.",
        )

    # Dataset alignment is positive; component P1 direction applies only to global.
    devices = {device: DevicePeriod(abs(aligned["period"]), aligned["unit"])}
    devices.update(
        {name: period for name, period in frame.devices.items() if name != device}
    )
    # These are already owner-projected scalars, not raw driver Info settings.
    values: dict[str, float] = {}
    for name, scalar in aligned.get("device_snapshot", {}).items():
        if name in devices and name != device:
            require_matching_device_unit(name, scalar.get("unit"), devices[name].unit)
            values[name] = scalar["value"]
    values[device] = spectrum_device_value_at_flux(aligned, flux=0.5)
    return (
        PredictorFlux(
            offset_for_flux(devices, values, flux=0.5),
            {name: period.period for name, period in devices.items()},
            {name: period.unit for name, period in devices.items()},
        ),
        FluxWritebackReceipt("written", device, None),
    )


# ADR-0072: callers pass an aligned spectrum; GUI fit-state checks stay outside core.
def export_fluxdep_fit(
    entry: ResultEntry,
    component: str,
    params: tuple[float, float, float],
    alignment_from: str,
    aligned: SpectrumResult,
    *,
    planner: ExportPlanner,
    flux_context_provider: ComponentFluxProvider | None,
) -> FitExportReceipt:
    """Export (EJ, EC, EL) in GHz for a global component using an aligned spectrum.

    The planner proposes component-relative writes for the aligned spectrum;
    the provider projects native units and the component flux frame. Write the
    v2 predictor, then the declared energies and plan fields, then a ledger
    event naming alignment_from. Without a calibrated frame, a matching scanned
    device, or (for multiple devices) an acquisition snapshot, skip only the
    predictor and leave an existing predictor intact.

    An unknown or non-fluxonium component raises ValueError before planning.
    A missing provider raises ValueError after planning, before any write.
    Planner/provider errors, invalid used scalars and unit mismatches also fail
    before any write. Written calibration uses the planner's device unit; predictor
    inversion checks only the other snapshot scalars it uses. Neither check
    converts units. I/O or schema failure preserves successful earlier writes
    and returns no receipt; there is no retry or cross-file rollback.
    """
    parameters = entry.parameters()
    parameters.refresh()
    model = _export_component(entry, component)
    plan = planner(model, aligned)
    context = component_flux_context(entry, component, flux_context_provider)
    _require_planned_device_unit(plan.flux_writeback, aligned["unit"], context)
    flux, predictor_writeback = _predictor_flux(context, aligned)

    EJ, EC, EL = params
    savepath = None
    if flux is not None:
        predictor = PredictorFile(
            model="fluxonium",
            params=FluxoniumParams(EJ=EJ, EC=EC, EL=EL),
            flux=flux,
            source=PredictorSource(run_id=None, created_at=None),
        )
        path = entry.predictors_path / f"{component}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        save_predictor_file(path, predictor)
        savepath = str(path)

    with parameters.edit() as draft:
        for field, value in {"EJ": EJ, "EC": EC, "EL": EL}.items():
            if field in type(model).model_fields:
                draft.set(f"{component}.{field}", value)
        for field, value in plan.fields.items():
            draft.set(f"{component}.{field}", value)
    analysis_id = entry.record_analysis(
        "fluxdep",
        run_ids=[],
        summary={
            "component": component,
            "predictor": savepath,
            "EJ": EJ,
            "EC": EC,
            "EL": EL,
            "alignment_from": alignment_from,
        },
    )
    return FitExportReceipt(
        savepath,
        params,
        alignment_from,
        component,
        analysis_id,
        plan.flux_writeback,
        predictor_writeback,
    )
