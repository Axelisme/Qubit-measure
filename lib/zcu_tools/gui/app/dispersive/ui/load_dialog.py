"""One-tone source selection over the shared native/Labber chooser."""

from __future__ import annotations

from typing import NamedTuple

from qtpy.QtWidgets import QWidget

from zcu_tools.datafile import Container, LabberData
from zcu_tools.gui.app.analysis_project.native import NativeSpectrumSelection
from zcu_tools.gui.app.analysis_project.native_dialog import (
    DeviceChoices,
    NativeSpectrumDialog,
)
from zcu_tools.gui.app.dispersive.services.load import onetone_source_snapshot
from zcu_tools.gui.widgets.load_dialog import LoadLocation


class LoadOnetoneRequest(NamedTuple):
    """Exact source path and predictor device, with format-specific options.

    device is the trimmed instrument name. transpose_axes applies only to
    Labber. selection names the native variable and axis, or is None for Labber.
    """

    filepath: str
    device: str
    transpose_axes: bool
    selection: NativeSpectrumSelection | None = None


class LoadOnetoneDialog(NativeSpectrumDialog):
    """Offer predictor-provided devices without reading a predictor or component."""

    def __init__(
        self,
        devices: DeviceChoices,
        parent: QWidget | None = None,
        *,
        experiments: frozenset[str],
        location: LoadLocation | None = None,
    ) -> None:
        """Preview one-tone sources with caller-supplied predictor device choices.

        devices lists the predictor's instrument names and preselected text.
        experiments contains the exact native run names accepted by Skip.
        location restores the chooser directory or folder cursor without
        previewing.
        """
        super().__init__(devices, experiments, parent, location=location)
        self.setWindowTitle("Load one-tone spectrum")

    def _source_load_error(self, source: Container | LabberData) -> str:
        try:
            onetone_source_snapshot(source, self._device_choices.names)
        except ValueError as error:
            return str(error)
        return ""

    def result_request(self) -> LoadOnetoneRequest | None:
        """Return explicit source choices, or None without path/required fields."""
        source = self._source_options()
        if source is None:
            return None
        return LoadOnetoneRequest(
            source.filepath, source.device, source.transpose_axes, source.selection
        )
