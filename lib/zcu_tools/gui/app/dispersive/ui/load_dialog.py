"""One-tone source selection over the shared native/Labber chooser."""

from __future__ import annotations

from typing import NamedTuple

from qtpy.QtWidgets import QWidget

from zcu_tools.gui.app.analysis_project.native import NativeSpectrumSelection
from zcu_tools.gui.app.analysis_project.native_dialog import (
    ONETONE_EXPERIMENTS,
    DeviceChoices,
    NativeSpectrumDialog,
)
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
        location: LoadLocation | None = None,
    ) -> None:
        """Preview one-tone sources with caller-supplied predictor device choices.

        devices lists the predictor's instrument names and preselected text.
        location restores the chooser directory or folder cursor without
        previewing.
        """
        super().__init__(devices, ONETONE_EXPERIMENTS, parent, location=location)
        self.setWindowTitle("Load one-tone spectrum")

    def result_request(self) -> LoadOnetoneRequest | None:
        """Return explicit source choices, or None without path/required fields."""
        device = self.device_name()
        if device is None or not self._ok_button.isEnabled():
            return None
        selection = self.native_selection()
        if self.is_native_source and selection is None:
            return None
        return LoadOnetoneRequest(
            self._filepath,
            device,
            self._transpose if not self.is_native_source else False,
            selection,
        )
