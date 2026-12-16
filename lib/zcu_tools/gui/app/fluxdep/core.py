"""Flux-dependence helpers independent of GUI state (ADR-0072)."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from zcu_tools.analysis.flux import FluxFrame
from zcu_tools.analysis.fluxdep.flux_frame import (
    DerivedFluxFrame,
    FrameScan,
    derive_flux_frame,
)
from zcu_tools.gui.app.analysis_project.core import ExportTarget
from zcu_tools.resources.entry import snapshot
from zcu_tools.resources.entry.schema import ComponentSchema, ParameterDocument
from zcu_tools.resources.entry.views import EditView, document_value, source_path
from zcu_tools.resources.fluxdep_session_file import FluxdepSpectrum
from zcu_tools.resources.predictor_file import (
    PredictorFile,
    PredictorFlux,
    PredictorSource,
    save_predictor_file,
    validate_predictor_file,
)
from zcu_tools.simulate.fluxonium.predict import FluxoniumParams


@dataclass(frozen=True)
class ComponentExportPlan:
    """Period writes and warnings produced without I/O by a lab planner.

    fields maps component-relative dotted paths to signed native periods. The
    last path segment is the device name and must be unique in the plan. This
    contains only period fields, never an offset or EJ/EC/EL. The exporter
    supplies the energies separately for fields declared on the schema.
    warnings are English messages for the caller to present, or an empty tuple.
    The planner receives a detached current component and the derived dataset
    frame. It raises ValueError when it cannot plan a write for that component.
    """

    fields: Mapping[str, float]
    warnings: tuple[str, ...]


ExportPlanner = Callable[[ComponentSchema, DerivedFluxFrame], ComponentExportPlan]


@dataclass(frozen=True)
class FitExportReceipt:
    """Receipt returned only after a fit export writes its output.

    savepath is the predictor path written. params is (EJ, EC, EL) in GHz.
    frame gives the zero-output offset and signed native device periods.
    spectrums names the aligned scans used, in load order. With no component
    writeback, component is None and period_changes is empty; otherwise they
    identify the target and map written devices to (old or None, new) periods.
    warnings contains diagnostics for the caller to present, or an empty tuple.
    """

    savepath: Path
    params: tuple[float, float, float]
    frame: FluxFrame
    spectrums: tuple[str, ...]
    component: str | None
    period_changes: Mapping[str, tuple[float | None, float]]
    warnings: tuple[str, ...]


def _aligned_scans(spectrums: Mapping[str, FluxdepSpectrum]) -> list[FrameScan]:
    scans: list[FrameScan] = []
    segment = 0
    for index, (name, spectrum) in enumerate(spectrums.items()):
        if index and spectrum.flux_jump:
            segment += 1
        if (alignment := spectrum.alignment) is not None:
            scans.append(
                FrameScan(
                    name=name,
                    device=spectrum.device,
                    unit=spectrum.unit,
                    half=alignment.half,
                    period=alignment.period,
                    snapshot=spectrum.device_snapshot,
                    segment=segment,
                )
            )
    return scans


def _check_predictor_destination(path: Path) -> None:
    if not path.parent.is_dir():
        raise ValueError(f"Predictor parent directory does not exist: {path.parent}")
    if path.is_dir():
        raise ValueError(f"Predictor path is a directory: {path}")


def _apply_period_fields(
    draft: EditView,
    document: ParameterDocument,
    component: str,
    fields: Mapping[str, float],
) -> dict[str, tuple[float | None, float]]:
    changes: dict[str, tuple[float | None, float]] = {}
    for field, period in fields.items():
        parts = field.split(".")
        if not all(part.strip() for part in parts):
            raise ValueError(f"Invalid period field path: {field!r}")
        device = parts[-1]
        if device in changes:
            raise ValueError(f"Planner returned duplicate period device {device!r}.")
        path = f"{component}.{field}"
        try:
            old = document_value(document, path)
        except AttributeError:
            old = None  # An existing period mapping may have no entry for this device.
        if old is not None and (
            isinstance(old, bool) or not isinstance(old, (int, float))
        ):
            raise ValueError(f"Existing period at {path!r} must be a number.")
        try:
            draft.set(path, period)
        except (AttributeError, KeyError) as exc:
            raise ValueError(f"Cannot write planned period at {path!r}: {exc}") from exc
        changes[device] = (old, period)
    return changes


# ADR-0082: commit global and predictor separately after validating both inputs.
def _write_component(
    target: ExportTarget,
    planner: ExportPlanner,
    params: tuple[float, float, float],
    derived: DerivedFluxFrame,
    predictor_path: Path,
) -> tuple[dict[str, tuple[float | None, float]], tuple[str, ...]]:
    global_view = target.entry.parameters()
    global_path = source_path(global_view)
    if predictor_path.resolve() == global_path.resolve() or (
        predictor_path.exists()
        and global_path.exists()
        and predictor_path.samefile(global_path)
    ):
        raise ValueError(
            "Predictor path must not be the selected entry's global parameters file."
        )
    with global_view.edit() as draft:
        document = snapshot(draft)
        model = target.require_current(document)
        plan = planner(model, derived)
        for field, value in zip(("EJ", "EC", "EL"), params, strict=True):
            if field in type(model).model_fields:
                draft.set(f"{target.component}.{field}", value)
        changes = _apply_period_fields(draft, document, target.component, plan.fields)
    return changes, plan.warnings


# ADR-0072: callers pass spectra by source; GUI fit-state checks stay outside core.
def export_fluxdep_fit(
    predictor_path: Path,
    params: tuple[float, float, float],
    spectrums: Mapping[str, FluxdepSpectrum],
    *,
    target: ExportTarget | None = None,
    planner: ExportPlanner | None = None,
) -> FitExportReceipt:
    """Write a v2 fluxonium predictor at predictor_path (parent must exist).

    params is the current (EJ, EC, EL) in GHz. Pass all loaded spectra in
    load order, keyed by source name: flux jumps across that order define
    segments, and the aligned spectra supply the frame independently of
    any picked points or search selection. Return the written path, frame
    and diagnostics. Supply target with a planner to additionally update the
    selected global component's declared energies and planned periods. The
    planner is unused without a target. No ledger is written.

    Invalid destination, frame, predictor, target or global changes fail before
    either file is written. With a target, reload and validate global in its edit,
    commit global first, then atomically replace the predictor. I/O errors do
    not roll back committed files. If only predictor I/O fails, the raised
    OSError identifies the already-updated component and permits a retry.
    """
    _check_predictor_destination(predictor_path)
    scans = _aligned_scans(spectrums)
    derived = derive_flux_frame(scans)
    frame = derived.frame
    EJ, EC, EL = params
    predictor = PredictorFile(
        model="fluxonium",
        params=FluxoniumParams(EJ=EJ, EC=EC, EL=EL),
        flux=PredictorFlux(
            frame.offset,
            {name: device.period for name, device in frame.devices.items()},
            {name: device.unit for name, device in frame.devices.items()},
        ),
        source=PredictorSource(run_id=None, created_at=None),
    )
    validate_predictor_file(predictor)
    changes: dict[str, tuple[float | None, float]] = {}
    warnings = derived.warnings
    if target is not None:
        if planner is None:
            raise ValueError("An export planner is required to update a component.")
        changes, writeback_warnings = _write_component(
            target, planner, params, derived, predictor_path
        )
        warnings += writeback_warnings
    component = target.component if target is not None else None
    try:
        save_predictor_file(predictor_path, predictor)
    except OSError as exc:
        if component is None:
            raise
        raise OSError(
            f"Component {component!r} global parameters were updated, but the predictor "
            f"was not written: {exc}. Fix the error and Export again."
        ) from exc
    return FitExportReceipt(
        predictor_path,
        params,
        frame,
        tuple(scan.name for scan in scans),
        component,
        changes,
        warnings,
    )
