"""Qt-free projection and export for dispersive analysis (ADR-0072)."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from zcu_tools.analysis.flux import (
    FluxFrame,
    flux_from_device_values,
    select_fixed_flux_values,
)
from zcu_tools.datafile import Container, LabberData
from zcu_tools.device import snapshot_scalar_values
from zcu_tools.experiment.native_persistence import metadata_from_container
from zcu_tools.gui.app.analysis_project.core import (
    ExportTarget,
    validate_export_destination,
)
from zcu_tools.resources.analysis_source import AnalysisSource
from zcu_tools.resources.dispersive_file import (
    DispersiveFile,
    DispersiveParams,
    PlotTransitions,
    load_dispersive_file,
    save_dispersive_file,
)
from zcu_tools.resources.entry import snapshot, source_path


def onetone_source_snapshot(
    source: Container | LabberData,
) -> Mapping[str, Mapping[str, object]] | None:
    """Return recorded native device settings, or None for unrecorded settings.

    The source has already been read. Invalid recorded native metadata raises
    ValueError rather than being treated as absent.
    """
    if isinstance(source, Container) and "metadata" in source.docs:
        return metadata_from_container(source).device_snapshot
    return None


@dataclass(frozen=True)
class OnetoneFluxProjection:
    """One-tone flux axis in Phi0 and names of devices assumed to be at zero."""

    fluxs: NDArray[np.float64]
    zero_devices: tuple[str, ...]


def project_onetone_flux(
    frame: FluxFrame,
    device: str,
    unit: str,
    dev_values: NDArray[np.float64],
    snapshot: Mapping[str, Mapping[str, object]] | None,
) -> OnetoneFluxProjection:
    """Project a one-dimensional dev_values axis in the scanned device's unit.

    frame supplies the predictor's device periods and offset. The scanned
    device uses dev_values in unit, not its own snapshot setting. snapshot
    supplies fixed settings for the other predictor devices; None means no
    settings were recorded. Return fluxs in Phi0 in the original sample order
    and list devices with no recorded value in zero_devices (each contributes
    zero). An omitted value_unit on a recorded setting means native; an explicit
    blank unit raises ValueError when reading the setting, before the unit
    compatibility check. Unknown scanned devices, invalid used values and
    incompatible units also raise ValueError. No unit conversion is performed.
    """

    def read_value(name: str) -> tuple[float, str] | None:
        scalar = snapshot_scalar_values(snapshot or {}, (name,)).get(name)
        return None if scalar is None else (scalar.value, scalar.unit)

    fixed = select_fixed_flux_values(frame, device, unit, read_value=read_value)
    fluxs = np.array(
        [
            flux_from_device_values(frame, {**fixed.fixed_values, device: float(value)})
            for value in dev_values
        ],
        dtype=np.float64,
    )
    return OnetoneFluxProjection(fluxs, fixed.zero_devices)


def export_dispersive_fit(
    output_path: Path,
    g: float,
    bare_rf: float,
    *,
    target: ExportTarget | None = None,
) -> None:
    """Write accepted coupling g and bare resonator frequency bare_rf in GHz.

    The parent of output_path must exist. Preserve plot_transitions from an
    existing readable dispersive file and replace the rest. An invalid path,
    document, target or global field value fails before either file is written.

    A target must declare ext. Commit the GHz values to ext.g and ext.bare_rf
    in global, leaving other keys and fields alone, then atomically replace
    the output. No ledger is written. If output I/O fails after a global update,
    the OSError identifies the updated component and keys and the output path;
    there is no cross-file rollback.
    """
    global_view = None if target is None else target.entry.parameters()
    validate_export_destination(
        output_path,
        label="Output",
        global_path=None if global_view is None else source_path(global_view),
        global_conflict_subject=f"Output {output_path}",
    )

    try:
        transitions = (
            load_dispersive_file(output_path).params.plot_transitions
            if output_path.exists() or output_path.is_symlink()
            else PlotTransitions()
        )
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read existing output {output_path}: {exc}") from exc

    document = DispersiveFile(
        format="zcu.dispersive",
        version=1,
        params=DispersiveParams(g=g, bare_rf=bare_rf, plot_transitions=transitions),
        source=AnalysisSource(
            run_id=None, created_at=datetime.now(timezone.utc).isoformat()
        ),
    )
    if target is not None and global_view is not None:
        with global_view.edit() as draft:
            model = target.require_current(snapshot(draft))
            if "ext" not in type(model).model_fields:
                raise ValueError(
                    f"Component {target.component!r} is missing an ext field."
                )
            draft.set(f"{target.component}.ext.g", g)
            draft.set(f"{target.component}.ext.bare_rf", bare_rf)
    try:
        save_dispersive_file(output_path, document)
    except OSError as exc:
        if target is None:
            raise
        raise OSError(
            f"Component {target.component!r} global parameters were updated "
            f"(ext.g, ext.bare_rf), but output {output_path} was not written: "
            f"{exc}. Fix the error and Export again."
        ) from exc
