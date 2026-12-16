"""Flux-dependence helpers independent of GUI state (ADR-0072)."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from zcu_tools.analysis.flux import FluxFrame
from zcu_tools.analysis.fluxdep.flux_frame import FrameScan, derive_flux_frame
from zcu_tools.analysis.fluxdep.models import SpectrumResult
from zcu_tools.resources.entry.schema import ComponentSchema
from zcu_tools.resources.fluxdep_session_file import FluxdepSpectrum
from zcu_tools.resources.predictor_file import (
    PredictorFile,
    PredictorFlux,
    PredictorSource,
    save_predictor_file,
)
from zcu_tools.simulate.fluxonium.predict import FluxoniumParams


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


# ADR-0072: callers pass spectra by source; GUI fit-state checks stay outside core.
def export_fluxdep_fit(
    predictor_path: Path,
    params: tuple[float, float, float],
    spectrums: Mapping[str, FluxdepSpectrum],
) -> FitExportReceipt:
    """Write a v2 fluxonium predictor at predictor_path (parent must exist).

    params is the current (EJ, EC, EL) in GHz. Pass all loaded spectra in
    load order, keyed by source name: flux jumps across that order define
    segments, and the aligned spectra supply the frame independently of
    any picked points or search selection. Return the written path, frame
    and derivation diagnostics. No entry, component or ledger is opened.

    Missing alignment, incompatible units and other invalid frame or
    predictor data raise ValueError before any write. I/O errors propagate;
    replacing an existing predictor is atomic.
    """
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
    save_predictor_file(predictor_path, predictor)
    return FitExportReceipt(
        predictor_path,
        params,
        frame,
        tuple(scan.name for scan in scans),
        None,
        {},
        derived.warnings,
    )
