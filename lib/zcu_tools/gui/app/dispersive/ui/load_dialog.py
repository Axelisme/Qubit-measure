"""One-tone source selection over the shared native/Labber chooser."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from qtpy.QtWidgets import QWidget

from zcu_tools.analysis.flux import FluxFrame
from zcu_tools.datafile import Container, LabberData
from zcu_tools.gui.app.analysis_project.native_dialog import (
    DeviceChoices,
    NativeSpectrumDialog,
)
from zcu_tools.gui.app.analysis_project.native_dialog import (
    LoadOnetoneRequest as LoadOnetoneRequest,
)
from zcu_tools.gui.app.dispersive.core import (
    onetone_source_snapshot,
    project_onetone_flux,
)
from zcu_tools.gui.widgets.load_dialog import LoadLocation


def zero_devices_notice(devices: tuple[str, ...]) -> str:
    """Name the predictor devices with no recorded scalar value."""
    if not devices:
        return ""
    return f"No recorded value for {', '.join(devices)}; assuming zero."


class LoadOnetoneDialog(NativeSpectrumDialog):
    """Preview one-tone sources against an already-loaded predictor frame."""

    def __init__(
        self,
        frame: FluxFrame,
        parent: QWidget | None = None,
        *,
        experiments: frozenset[str],
        location: LoadLocation | None = None,
    ) -> None:
        """Use the frame's first device by default, without reading another file.

        experiments contains the exact native run names accepted by Skip.
        location restores the chooser directory or folder cursor without
        previewing.
        """
        self._frame = frame
        names = tuple(frame.devices)
        choices = DeviceChoices(names, default=names[0] if names else "", closed=True)
        super().__init__(choices, experiments, parent, location=location)
        self.setWindowTitle("Load one-tone spectrum")

    def _source_load_notice(
        self,
        source: Container | LabberData,
        device: str,
        unit: str,
        dev_values: NDArray[np.float64],
    ) -> str:
        projection = project_onetone_flux(
            self._frame, device, unit, dev_values, onetone_source_snapshot(source)
        )
        return zero_devices_notice(projection.zero_devices)

    def result_request(self) -> LoadOnetoneRequest | None:
        """Return explicit source choices, or None without path/required fields."""
        return self._source_options()
