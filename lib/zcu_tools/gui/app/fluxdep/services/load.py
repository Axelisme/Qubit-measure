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
from zcu_tools.gui.app.fluxdep.state import (
    FluxDepState,
    SpectrumEntry,
    SpecType,
)
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.simulate import value2flux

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

    def load_spectrum(
        self,
        filepath: str,
        spec_type: SpecType,
        device: str,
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
        a duplicate source, unknown_spectrum
        for absent inheritance, spectrum_not_2d for an invalid Labber grid,
        or unusable_spectrum for fewer than two traces without NaN or infinite
        values in the retained grid, before State publication.
        FailedPreconditionError reports alignment_not_seeded when the source has
        neither committed nor seeded alignment. Native I/O and
        parsing failures propagate without caller-correctable classification.
        """
        device = device.strip()
        if not device:
            raise InvalidInputError("Enter a device name", reason_code="invalid_device")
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
                alignment_seeded=True,
            )
            entries.append(entry)
        names: list[str] = []
        for entry in entries:
            self._state.put_spectrum(entry)
            names.append(entry.name)
        logger.debug("load_processed_spectrums: %d from %r", len(names), filepath)
        return names
