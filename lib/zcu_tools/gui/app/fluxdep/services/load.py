"""LoadService — read a raw spectrum hdf5 into a SpectrumEntry.

Native Container arrays use the shared explicit spectrum projection; metadata
uses experiment.native_persistence and scalar values use the device owner.
Labber files use the shared Labber projection and keep the unnamed_device instrument.
Both paths use format_rawdata for GHz and monotonic ordering. No experiment.v2
or lab definitions are imported. OneTone/TwoTone only select downstream tools.

This module is the synchronous core. Wrapping it in a worker thread + OperationGate
(so a slow load degrades to an operation handle, like measure's run/device setup)
is layered on top later; keeping the core sync makes it directly testable.
"""

from __future__ import annotations

import logging
import os

import numpy as np

from zcu_tools.analysis.flux import (
    ComponentFluxContext,
    DevicePeriod,
    FluxFrame,
    device_value_at_flux,
    require_matching_device_unit,
)
from zcu_tools.analysis.fluxdep import project_native_spectrum
from zcu_tools.analysis.fluxdep.io import load_spectrums
from zcu_tools.analysis.fluxdep.models import DeviceSnapshotValue, PointsData
from zcu_tools.analysis.fluxdep.native import project_labber_spectrum
from zcu_tools.analysis.spectrum import SpectrumData, format_rawdata
from zcu_tools.datafile import Container, read_spectrum_source
from zcu_tools.device import snapshot_scalar_values
from zcu_tools.experiment.native_persistence import device_snapshot_from_container
from zcu_tools.gui.app.analysis_project.native import NativeSpectrumSelection
from zcu_tools.gui.app.fluxdep.core import (
    ComponentFluxProvider,
    ExportPlanner,
    component_flux_context,
    require_export_unit,
)
from zcu_tools.gui.app.fluxdep.state import (
    FluxDepState,
    SpectrumEntry,
    SpecType,
    spectrum_result_from_entry,
)
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.simulate import value2flux

logger = logging.getLogger(__name__)


def _empty_points() -> PointsData:
    """A points block with no selected points yet (filled by PointsService)."""
    empty = np.empty(0, dtype=np.float64)
    return PointsData(dev_values=empty.copy(), fluxs=empty.copy(), freqs=empty.copy())


class LoadService:
    """Loads raw spectrum hdf5 files into the State's spectrum collection."""

    def __init__(
        self,
        state: FluxDepState,
        *,
        flux_context_provider: ComponentFluxProvider | None = None,
        export_planner: ExportPlanner | None = None,
    ) -> None:
        self._state = state
        self._flux_context_provider = flux_context_provider
        self._export_planner = export_planner

    def flux_context(self) -> ComponentFluxContext | None:
        """Return the target's injected context, or None without an opened target.

        Missing/rejecting providers raise ValueError naming component and kind.
        """
        target = self._state.project
        if target is None:
            return None
        return component_flux_context(
            target.resource, target.component, self._flux_context_provider
        )

    def load_spectrum(
        self,
        filepath: str,
        spec_type: SpecType,
        inherit_from: str | None = None,
        *,
        transpose_axes: bool = False,
        selection: NativeSpectrumSelection | None = None,
    ) -> str:
        """Load ``filepath`` as a new spectrum and write it into State.

        The spectrum identity is the source file's absolute realpath.
        ``inherit_from`` (an existing spectrum identity with committed or seeded
        alignment) seeds this spectrum's
        flux alignment as an initial guess;
        omitted, the alignment starts at the identity (flux_half=0, period=1) and
        is refined later by the line-picker. The loaded ``fluxs`` are derived from
        whatever alignment is in effect at load time (re-derived on alignment).

        selection is required for native Container inputs and explicitly names
        variable, device axis and instrument. Native axis units are retained;
        metadata comes from the same Container, and unrecorded snapshots stay
        None. Saved scalars must be valid finite values, including the scanned
        device. With a calibrated source frame, other recorded devices must
        match context unit strings exactly. Mismatches raise ValueError naming
        device and both units before state publication. The scanned snapshot
        unit is retained without comparison; the spectrum unit comes from the
        native axis. Missing scalars stay absent.
        Only injected component context supplies legal named devices.
        Missing/rejecting providers permit only the explicit unnamed_device
        isolation choice, whose provider error the UI presents before submission.
        ``transpose_axes=True`` swaps only legacy Labber coordinates; it never
        overrides explicit native axes.

        Returns the spectrum identity. InvalidInputError reports
        spectrum_name_conflict before reading a duplicate source, unknown_spectrum
        for absent inheritance, or spectrum_not_2d with the Labber projection
        diagnostic for an invalid grid, before State publication.
        FailedPreconditionError reports alignment_not_seeded when the source has
        neither committed nor seeded alignment. Native I/O and
        parsing failures propagate without caller-correctable classification.
        """
        name = self._new_spectrum_identity(filepath)
        source = read_spectrum_source(name)
        snapshots: dict[str, DeviceSnapshotValue] | None = None
        if isinstance(source, Container):
            if selection is None:
                raise InvalidInputError(
                    "Native input requires variable and device_axis",
                    reason_code="native_selection_required",
                )
            projected = project_native_spectrum(
                source, variable=selection.variable, device_axis=selection.device_axis
            )
            device = selection.device
            try:
                context = self.flux_context()
            except ValueError as error:
                if device != "unnamed_device":
                    raise
                logger.warning("%s; loading as explicit unnamed_device", error)
                context = None
            choices = (
                tuple(context.frame.devices)
                if context is not None and context.frame is not None
                else ("unnamed_device",)
            )
            if device not in choices:
                raise InvalidInputError(
                    f"Unknown native device {device!r}; choose from {list(choices)}",
                    reason_code="unknown_device",
                )
            if "metadata" in source.docs:
                snapshot = device_snapshot_from_container(source)
                if snapshot is not None:
                    scalars = snapshot_scalar_values(
                        snapshot, context.units if context is not None else [device]
                    )
                    if (
                        context is not None
                        and context.frame is not None
                        and device in context.frame.devices
                    ):
                        for name, scalar in scalars.items():
                            if name != device:
                                require_matching_device_unit(
                                    name, scalar.unit, context.units.get(name)
                                )
                    snapshots = {
                        name: DeviceSnapshotValue(value=value.value, unit=value.unit)
                        for name, value in scalars.items()
                    }
        else:
            device = "unnamed_device"
            try:
                projected = project_labber_spectrum(source, transpose=transpose_axes)
            except ValueError as error:
                raise InvalidInputError(
                    f"{name!r} is not a 2D spectrum: {error}",
                    reason_code="spectrum_not_2d",
                ) from error
        unit = projected.unit
        dev_values, freqs, signals2d = format_rawdata(
            projected.dev_values, projected.freqs_mhz * 1e6, projected.signals
        )

        flux_half, flux_int, flux_period = self._initial_alignment(inherit_from)
        fluxs = value2flux(dev_values, flux_half, flux_period)

        raw = SpectrumData(
            dev_values=dev_values.astype(np.float64),
            fluxs=np.asarray(fluxs, dtype=np.float64),
            freqs=freqs.astype(np.float64),
            signals=signals2d.astype(np.complex128),
        )

        entry = SpectrumEntry(
            name=name,
            spec_type=spec_type,
            raw=raw,
            points=_empty_points(),
            flux_half=flux_half,
            flux_int=flux_int,
            flux_period=flux_period,
            device=device,
            unit=unit,
            device_snapshot=snapshots,
            alignment_seeded=inherit_from is not None,
            inherited_from=inherit_from,
        )
        self._state.put_spectrum(entry)
        logger.debug("load_spectrum: %r as %s", name, spec_type)
        return name

    def _new_spectrum_identity(self, filepath: str) -> str:
        """Resolve the source's realpath and reject it if already loaded."""
        identity = os.path.realpath(filepath)
        if identity in self._state.spectrums:
            raise InvalidInputError(
                f"Spectrum {identity!r} is already loaded. Remove it before reloading.",
                reason_code="spectrum_name_conflict",
            )
        return identity

    def _initial_alignment(
        self, inherit_from: str | None
    ) -> tuple[float, float, float]:
        """Seed alignment from an existing spectrum, or the identity default."""
        if inherit_from is None:
            return 0.0, 0.0, 1.0
        src = self._state.get_spectrum(inherit_from)
        if not src.can_seed_alignment:
            raise FailedPreconditionError(
                f"Spectrum {inherit_from!r} has no alignment to inherit",
                reason_code="alignment_not_seeded",
            )
        return src.flux_half, src.flux_int, src.flux_period

    def load_processed_spectrums(self, filepath: str) -> list[str]:
        """Restore a processed ``spectrums.hdf5`` (alignment + selected points).

        Each restored spectrum is aligned and picking-completed, including zero
        points, so it shows in ResultPreview. Return loaded names. Read the
        persisted spectrum type; legacy missing type defaults to "TwoTone".
        No workflow metadata is required beyond the processed spectrum payload.
        Reject the entire restore with InvalidInputError if any name already
        exists, listing all conflicts before publishing any spectrum. Before any
        publication, query the configured export planner with each restored
        alignment and require its written device's context unit to match the
        axis. Mismatches raise ValueError naming the device and both units;
        no conversion or fitting is performed.
        """
        spectrums = load_spectrums(filepath)
        conflicts = [name for name in spectrums if name in self._state.spectrums]
        if conflicts:
            raise InvalidInputError(
                "Processed spectrum names already exist: " + ", ".join(conflicts),
                reason_code="spectrum_name_conflict",
            )
        target = self._state.project
        entries: list[SpectrumEntry] = []
        for name, result in spectrums.items():
            spec_type: SpecType = (
                "OneTone" if result.get("type") == "OneTone" else "TwoTone"
            )
            frame = FluxFrame(
                offset=result["offset"],
                devices={
                    result["device"]: DevicePeriod(result["period"], result["unit"])
                },
            )
            entry = SpectrumEntry(
                name=name,
                spec_type=spec_type,
                raw=result["spectrum"],
                points=result["points"],
                flux_half=device_value_at_flux(
                    frame, {}, device_name=result["device"], flux=0.5
                ),
                flux_int=device_value_at_flux(
                    frame, {}, device_name=result["device"], flux=0.0
                ),
                flux_period=result["period"],
                device=result["device"],
                unit=result["unit"],
                device_snapshot=result.get("device_snapshot"),
                aligned=True,
                points_completed=True,
                alignment_seeded=True,
            )
            if target is not None and self._export_planner is not None:
                require_export_unit(
                    target.resource,
                    target.component,
                    spectrum_result_from_entry(entry),
                    planner=self._export_planner,
                    flux_context_provider=self._flux_context_provider,
                )
            entries.append(entry)
        names: list[str] = []
        for entry in entries:
            self._state.put_spectrum(entry)
            names.append(entry.name)
        logger.debug("load_processed_spectrums: %d from %r", len(names), filepath)
        return names
