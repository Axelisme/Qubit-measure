"""Shared native/Labber spectrum chooser with caller-supplied device names."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from qtpy.QtCore import QSignalBlocker, Qt
from qtpy.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from zcu_tools.analysis.fluxdep import project_native_spectrum
from zcu_tools.analysis.fluxdep.native import project_labber_spectrum
from zcu_tools.datafile import Container, LabberData, read_spectrum_source
from zcu_tools.device import snapshot_numeric_names
from zcu_tools.experiment.native_persistence import device_snapshot_from_container
from zcu_tools.gui.widgets.load_dialog import LoadDataDialog, LoadLocation

from .native import NativeSpectrumSelection


@dataclass(frozen=True)
class DeviceChoices:
    """Device combo entries; the combo also accepts typed names.

    names lists the caller's devices in display order. The dropdown combines
    these entries with the file's numeric snapshot devices. closed restricts the
    dropdown to shared names if any, and accepts only names from the caller;
    otherwise the dropdown is a union and any nonblank name is allowed.
    default is the caller's fallback text, or blank if there is no default.
    """

    names: tuple[str, ...]
    default: str
    closed: bool


class LoadOnetoneRequest(NamedTuple):
    """Exact source path and device, with format-specific options.

    device is the trimmed instrument name. transpose_axes applies only to
    Labber. selection names the native variable and axis, or is None for Labber.
    """

    filepath: str
    device: str
    transpose_axes: bool
    selection: NativeSpectrumSelection | None = None


class NativeSpectrumDialog(LoadDataDialog):
    """Preview native and Labber spectra with an editable Device combo.

    Unique 2-D complex variables and unambiguous native axes are preselected.
    Labber uses the transpose control instead. An invalid preview or device
    disables submission. Subclasses may add controls and extend the shared
    source options with their own request fields.
    """

    def __init__(
        self,
        choices: DeviceChoices,
        experiments: frozenset[str],
        parent: QWidget | None = None,
        *,
        recorded_device: Callable[[Container], str | None],
        location: LoadLocation | None = None,
    ) -> None:
        """Use caller-supplied devices and Skip experiment names.

        location restores the chooser directory or folder position without
        opening a preview; parent is the Qt owner, if any. recorded_device
        reads the scanned instrument from a native Container, or returns None
        if the file contains no usable name. It is not called for Labber.
        """
        self._native_container: Container | None = None
        self._labber_source: LabberData | None = None
        self._device_choices = choices
        self._recorded_device = recorded_device
        self._source_error = ""
        super().__init__(experiments, parent, location=location)

    def _build_native_controls(self, rows: QVBoxLayout) -> QHBoxLayout:
        """Add the shared fields and error; return the fields' horizontal row."""
        native = QHBoxLayout()
        rows.addLayout(native)
        self._variable = QComboBox()
        self._variable.setObjectName("native_variable")
        self._device_axis = QComboBox()
        self._device_axis.setObjectName("native_device_axis")
        self._device = QComboBox()
        self._device.setObjectName("native_device")
        self._device.setEditable(True)
        self._device.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self._device.addItems(list(self._device_choices.names))
        self._device.setEditText(self._device_choices.default)
        editor = self._device.lineEdit()
        if editor is not None:
            editor.setObjectName("load.device.text")
        for caption, combo in (
            ("Variable:", self._variable),
            ("Device axis:", self._device_axis),
            ("Device:", self._device),
        ):
            native.addWidget(QLabel(caption))
            native.addWidget(combo, stretch=1)
        self._native_error = QLabel()
        self._native_error.setTextFormat(Qt.TextFormat.PlainText)
        self._native_error.setObjectName("native_input_error")
        self._native_error.setWordWrap(True)
        self._native_error.hide()
        rows.addWidget(self._native_error)
        self._variable.setEnabled(False)
        self._device_axis.setEnabled(False)
        self._device.setEnabled(False)
        self._scope.connect(self._variable.currentIndexChanged, self._choose_variable)
        self._scope.connect(self._device_axis.currentIndexChanged, self._native_preview)
        self._scope.connect(self._device.editTextChanged, self._update_load_eligibility)
        return native

    def _build_options(self, rows: QVBoxLayout) -> None:
        self._build_native_controls(rows).addWidget(self._axis_button)

    def _read_source(self, filepath: str) -> None:
        self._native_container = None
        self._labber_source = None
        self._source_error = ""
        self._device.setEnabled(False)
        for control in (self._variable, self._device_axis):
            control.clear()
            control.setEnabled(False)
        source: Container | LabberData | None = None
        try:
            source = read_spectrum_source(filepath) if filepath else None
            self._populate_device_choices(
                source if isinstance(source, Container) else None
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            self._source_error = str(error)
            self._populate_device_choices(None)
        else:
            if isinstance(source, LabberData):
                self._labber_source = source
                self._preview_labber(source, transpose=self._transpose)
            elif source is not None:
                self._populate_native(source)
        self._update_load_eligibility()

    def _populate_device_choices(self, source: Container | None) -> None:
        snapshot = (
            device_snapshot_from_container(source) if source is not None else None
        )
        recorded = snapshot_numeric_names(snapshot or {})
        choices = self._device_choices
        preferred = self._recorded_device(source) if source is not None else None
        default = preferred or choices.default
        if choices.closed:
            names = (
                tuple(name for name in choices.names if name in recorded)
                or choices.names
            )
            if default not in names:
                default = next(iter(names), "")
        else:
            names = tuple(dict.fromkeys((*choices.names, *recorded)))
        with QSignalBlocker(self._device):
            self._device.clear()
            self._device.addItems(list(names))
            self._device.setEditText(default)

    def _preview_labber(self, source: LabberData, *, transpose: bool) -> None:
        self._info.setText(
            "Labber · "
            + " · ".join(f"{axis.name} ({axis.unit or '—'})" for axis in source.axes)
        )
        try:
            projected = project_labber_spectrum(source, transpose=transpose)
        except ValueError as error:
            self._raw = None
            self._source_error = str(error)
            self._preview_notice = "No preview"
            return
        self._set_preview(
            projected.dev_values,
            projected.freqs_mhz * 1e6,
            projected.signals,
            unit=projected.unit,
        )
        self._axis_button.setEnabled(True)
        self._device.setEnabled(True)

    def _on_axes_changed(self) -> None:
        if self._labber_source is not None:
            self._preview_labber(
                self._labber_source, transpose=self._axis_button.isChecked()
            )
            self._update_load_eligibility()
        super()._on_axes_changed()

    def _populate_native(self, source: Container) -> None:
        for control in (self._variable, self._device_axis, self._device):
            control.setEnabled(True)
        self._axis_button.setChecked(False)
        self._variable.blockSignals(True)
        self._native_container = source
        self._variable.addItem("(choose variable)", userData=None)
        coordinates = {
            name
            for name, array in source.vars.items()
            if array.dims == (name,) and array.values.dtype.kind in "iuf"
        }
        candidates: list[str] = []
        for name, array in source.vars.items():
            dims = array.dims
            if (
                dims is not None
                and len(set(dims)) == len(dims) == 2
                and coordinates.issuperset(dims)
                and np.iscomplexobj(array.values)
            ):
                self._variable.addItem(name, userData=name)
                candidates.append(name)
        if len(candidates) == 1:
            self._variable.setCurrentText(candidates[0])
        self._variable.blockSignals(False)
        if not candidates:
            self._variable.setEnabled(False)
            self._device_axis.setEnabled(False)
            self._source_error = (
                "No 2-D complex signal with two real coordinate vectors."
            )
            return
        self._choose_variable()

    def _choose_variable(self) -> None:
        source = self._native_container
        if source is None:
            return
        self._device_axis.blockSignals(True)
        self._device_axis.clear()
        self._device_axis.addItem("(choose axis)", userData=None)
        name = self._variable.currentData()
        if name is not None:
            dims = source.vars[name].dims
            if dims is None:
                raise ValueError(f"Missing dimensions for spectrum {name!r}")
            for dim in dims:
                self._device_axis.addItem(dim, userData=dim)
            frequencies = [
                dim
                for dim in dims
                if source.vars[dim].unit in ("Hz", "kHz", "MHz", "GHz")
            ]
            if len(frequencies) == 1:
                device_axis = next(dim for dim in dims if dim != frequencies[0])
                self._device_axis.setCurrentText(device_axis)
        self._device_axis.blockSignals(False)
        self._native_preview()

    def _native_preview(self) -> None:
        source = self._native_container
        if source is None:
            return
        self._raw = None
        variable = self._variable.currentData()
        axis = self._device_axis.currentData()
        self._source_error = "Choose a variable and device axis."
        if variable is not None and axis is not None:
            try:
                spectrum = project_native_spectrum(
                    source, variable=variable, device_axis=axis
                )
            except ValueError as error:
                self._source_error = str(error)
            else:
                self._set_preview(
                    spectrum.dev_values,
                    spectrum.freqs_mhz,
                    spectrum.signals,
                    unit=spectrum.unit,
                )
        self._update_load_eligibility()
        self._render_preview()

    def _set_preview(
        self,
        dev_values: NDArray[np.float64],
        freqs: NDArray[np.float64],
        signals: NDArray[np.complex128],
        *,
        unit: str,
    ) -> None:
        try:
            dev_values, freqs, signals = self._prepare_preview(
                dev_values, freqs, signals
            )
        except ValueError as error:
            self._raw = None
            self._source_error = str(error)
            return
        self._raw = signals, dev_values, freqs
        self._preview_unit = unit
        self._source_error = ""

    def _prepare_preview(
        self,
        dev_values: NDArray[np.float64],
        freqs: NDArray[np.float64],
        signals: NDArray[np.complex128],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.complex128]]:
        """Adapt the selected device-major grid for display, preserving axis units.

        Raise ValueError to clear the preview, show the reason and disable OK.
        The default displays the grid unchanged.
        """
        return dev_values, freqs, signals

    def _source_load_notice(
        self,
        _source: Container | LabberData,
        _device: str,
        _unit: str,
        _dev_values: NDArray[np.float64],
        /,
    ) -> str:
        """Return a nonblocking notice, or raise ValueError to disable OK."""
        return ""

    def _update_load_eligibility(self) -> None:
        device = self.device_name()
        message = self._source_error
        if not message and self._raw is not None and device is None:
            choices = self._device_choices
            if not choices.closed:
                message = "Enter a device name."
            elif choices.names:
                message = "Choose a device from the predictor: " + ", ".join(
                    choices.names
                )
            else:
                message = "The predictor has no devices."
        notice = ""
        source = self._native_container or self._labber_source
        if (
            not message
            and self._raw is not None
            and device is not None
            and source is not None
        ):
            try:
                notice = self._source_load_notice(
                    source, device, self._preview_unit, self._raw[1]
                )
            except ValueError as error:
                message = str(error)
        self._native_error.setText(message or notice)
        self._native_error.setVisible(bool(message or notice))
        self._ok_button.setEnabled(self._raw is not None and not message)

    def device_name(self) -> str | None:
        """Return the trimmed name, or None if blank or outside closed choices."""
        name = self._device.currentText().strip()
        if not name or (
            self._device_choices.closed and name not in self._device_choices.names
        ):
            return None
        return name

    def native_selection(self) -> NativeSpectrumSelection | None:
        """Return explicit native choices, or None for Labber/unselected fields.

        Native callers must reject None when is_native_source is true. This
        method never infers the variable or axis at submission time.
        """
        if self._native_container is None:
            return None
        variable = self._variable.currentData()
        axis = self._device_axis.currentData()
        if not isinstance(variable, str) or not isinstance(axis, str):
            return None
        return NativeSpectrumSelection(variable, axis)

    def _source_options(self) -> LoadOnetoneRequest | None:
        """Return the submit-ready path and format options, or None if not ready."""
        device = self.device_name()
        if device is None or not self._ok_button.isEnabled():
            return None
        selection = self.native_selection()
        if self.is_native_source and selection is None:
            return None
        return LoadOnetoneRequest(
            self._filepath,
            device,
            not self.is_native_source and self._transpose,
            selection,
        )

    @property
    def is_native_source(self) -> bool:
        """Whether the current successfully decoded source is a Container."""
        return self._native_container is not None
