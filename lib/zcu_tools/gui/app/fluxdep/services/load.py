"""LoadService — read a raw spectrum hdf5 into a SpectrumEntry.

Native Container arrays use the shared explicit spectrum projection; metadata
uses experiment.native_persistence and scalar values use the device owner.
Labber files use the shared Labber projection. Both formats take a caller-selected device.
Both paths order the axes, convert frequencies to GHz and discard incomplete
traces. No experiment.v2 or lab definitions are imported. OneTone/TwoTone only
select downstream tools.

This module is the synchronous core. Wrapping it in a worker thread + OperationGate
(so a slow load degrades to an operation handle, like measure's run/device setup)
is layered on top later; keeping the core sync makes it directly testable.
"""

from __future__ import annotations

import logging
import os

import numpy as np

from zcu_tools.analysis.flux import (
    DevicePeriod,
    FluxFrame,
    device_value_at_flux,
)
from zcu_tools.analysis.fluxdep import project_native_spectrum
from zcu_tools.analysis.fluxdep.io import load_spectrums
from zcu_tools.analysis.fluxdep.models import DeviceSnapshotValue, NativePoints
from zcu_tools.analysis.fluxdep.native import project_labber_spectrum
from zcu_tools.analysis.spectrum import SpectrumData, drop_nan_traces, format_rawdata
from zcu_tools.datafile import Container, read_spectrum_source
from zcu_tools.device import snapshot_numeric_values
from zcu_tools.experiment.native_persistence import device_snapshot_from_container
from zcu_tools.gui.app.analysis_project.native import NativeSpectrumSelection
from zcu_tools.gui.app.fluxdep.services.alignment import AlignmentService
from zcu_tools.gui.app.fluxdep.state import (
    FluxDepState,
    SpectrumEntry,
    SpecType,
)
from zcu_tools.gui.expected_error import InvalidInputError

logger = logging.getLogger(__name__)


def _empty_points() -> NativePoints:
    """A points block with no selected points yet (filled by PointsService)."""
    empty = np.empty(0, dtype=np.float64)
    return NativePoints(dev_values=empty.copy(), freqs=empty.copy())


class LoadService:
    """Loads raw spectrum hdf5 files into the State's spectrum collection."""

    def __init__(self, state: FluxDepState) -> None:
        """Bind raw Load and processed Restore to the given spectrum collection."""
        self._state = state
        self._alignment = AlignmentService(state)

    def load_spectrum(
        self,
        filepath: str,
        spec_type: SpecType,
        device: str,
        alignment_source: str | None = None,
        *,
        transpose_axes: bool = False,
        selection: NativeSpectrumSelection | None = None,
    ) -> str:
        """Load ``filepath`` as a new spectrum and write it into State.

        The spectrum identity is the source file's absolute realpath.
        ``alignment_source`` optionally names an independent, aligned spectrum.
        The new spectrum starts aligned with the source's published values and
        follows subsequent changes. Without a source it starts unaligned, with
        the default flux projection (half=0, period=1).

        ``device`` is the instrument name for either format, stripped of
        surrounding whitespace. Native selection explicitly names the variable
        and device axis. Native axis units are retained without comparison to
        the component. Unrecorded snapshots stay None; recorded snapshots keep
        all finite numeric scalar values and raise ValueError for invalid units
        on those values.
        ``transpose_axes=True`` swaps only legacy Labber coordinates; it never
        overrides explicit native axes.

        Returns the spectrum identity. InvalidInputError reports
        invalid_device for blank names, spectrum_name_conflict before reading
        a duplicate file, invalid_alignment_source for an ineligible source,
        spectrum_not_2d for an invalid Labber grid,
        or unusable_spectrum for fewer than two traces without NaN or infinite
        values in the retained grid, before State publication.
        Native I/O, parsing and alignment mapping errors propagate. Failed
        alignment does not leave a spectrum in the collection.
        """
        device = device.strip()
        if not device:
            raise InvalidInputError("Enter a device name", reason_code="invalid_device")
        name = self._new_spectrum_identity(filepath)
        if alignment_source is not None:
            self._state.require_alignment_source(name, alignment_source)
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
            if "metadata" in source.docs:
                snapshot = device_snapshot_from_container(source)
                if snapshot is not None:
                    # ADR-0072: Load keeps all recorded numeric instruments, not only the swept one.
                    snapshots = {
                        name: DeviceSnapshotValue(value=value.value, unit=value.unit)
                        for name, value in snapshot_numeric_values(snapshot).items()
                    }
        else:
            try:
                projected = project_labber_spectrum(source, transpose=transpose_axes)
            except ValueError as error:
                raise InvalidInputError(
                    f"{name!r} is not a 2D spectrum: {error}",
                    reason_code="spectrum_not_2d",
                ) from error
        unit = projected.unit
        formatted = format_rawdata(
            projected.dev_values, projected.freqs_mhz * 1e6, projected.signals
        )
        try:
            dev_values, freqs, signals2d = drop_nan_traces(*formatted)
        except ValueError as error:
            raise InvalidInputError(
                str(error), reason_code="unusable_spectrum"
            ) from error

        raw = SpectrumData(
            dev_values=dev_values.astype(np.float64),
            fluxs=np.asarray(dev_values + 0.5, dtype=np.float64),
            freqs=freqs.astype(np.float64),
            signals=signals2d.astype(np.complex128),
        )

        entry = SpectrumEntry(
            name=name,
            spec_type=spec_type,
            raw=raw,
            points=_empty_points(),
            device=device,
            unit=unit,
            device_snapshot=snapshots,
        )
        self._state.put_spectrum(entry)
        if alignment_source is not None:
            try:
                self._alignment.link_alignment(name, alignment_source)
            except Exception:
                self._state.remove_spectrum(name)
                raise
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

    def load_processed_spectrums(self, filepath: str) -> list[str]:
        """Restore a processed ``spectrums.hdf5`` (alignment + selected points).

        Each restored spectrum is aligned with no source and picking-completed,
        including zero points, so it shows in ResultPreview. Return loaded names. Read the
        persisted spectrum type; legacy missing type defaults to "TwoTone".
        No workflow metadata is required beyond the processed spectrum payload.
        Reject the entire restore with InvalidInputError if any name already
        exists, listing all conflicts before publishing any spectrum. No open
        project, component context or export planner is required.
        """
        spectrums = load_spectrums(filepath)
        conflicts = [name for name in spectrums if name in self._state.spectrums]
        if conflicts:
            raise InvalidInputError(
                "Processed spectrum names already exist: " + ", ".join(conflicts),
                reason_code="spectrum_name_conflict",
            )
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
                points=NativePoints(
                    dev_values=result["points"]["dev_values"],
                    freqs=result["points"]["freqs"],
                ),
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
            )
            entries.append(entry)
        names: list[str] = []
        for entry in entries:
            self._state.put_spectrum(entry)
            names.append(entry.name)
        logger.debug("load_processed_spectrums: %d from %r", len(names), filepath)
        return names
