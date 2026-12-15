"""Fluxdep Type/Inherit controls and alignment overlay over the shared chooser."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
from matplotlib.axes import Axes
from numpy.typing import NDArray
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from zcu_tools.analysis.fluxdep.line_picker import HALF_FLUX_COLOR, INTEGER_FLUX_COLOR
from zcu_tools.analysis.spectrum import drop_nan_traces
from zcu_tools.gui.app.analysis_project import spectrum_display_name
from zcu_tools.gui.app.analysis_project.native import NativeSpectrumSelection
from zcu_tools.gui.app.analysis_project.native_dialog import (
    DeviceChoices,
    NativeSpectrumDialog,
)
from zcu_tools.gui.app.fluxdep.state import SpecType
from zcu_tools.gui.widgets.load_dialog import LoadLocation


class LoadRequest(NamedTuple):
    """Exact source path, tooling type, device, alignment seed and native choice.

    device is the trimmed name for either format. inherit_from is a seeded
    spectrum identity or None. transpose_axes applies only to Labber;
    selection names the native variable and axis, or is None for Labber.
    """

    filepath: str
    spec_type: SpecType
    device: str
    inherit_from: str | None
    transpose_axes: bool
    selection: NativeSpectrumSelection | None


class LoadSpectrumDialog(NativeSpectrumDialog):
    """Return a source request with fluxdep type and optional alignment inheritance."""

    def __init__(
        self,
        inherit_sources: Mapping[str, tuple[float, float]],
        devices: DeviceChoices,
        parent: QWidget | None = None,
        *,
        experiment_types: Mapping[str, SpecType],
        location: LoadLocation | None = None,
        last_type: SpecType = "TwoTone",
    ) -> None:
        """Offer seeded/aligned sources and caller-projected device options.

        inherit_sources maps names to half/integer positions for the preview.
        location restores a previous folder cursor or chooser directory without
        previewing. last_type is the fallback for files without a mapped run name.
        devices supplies the suggested names and initial Device text.
        experiment_types maps accepted native run names to their preselected Type.
        """
        self._inherit_sources = dict(inherit_sources)
        self._last_type = last_type
        self._experiment_types = dict(experiment_types)
        super().__init__(
            devices, frozenset(experiment_types), parent, location=location
        )

    def _build_options(self, rows: QVBoxLayout) -> None:
        row = QHBoxLayout()
        rows.addLayout(row)
        row.addWidget(QLabel("Type:"))
        self._type = QComboBox()
        self._type.setObjectName("load.type")
        self._type.addItems(["OneTone", "TwoTone"])
        self._type.setCurrentText(self._last_type)
        row.addWidget(self._type)
        row.addWidget(QLabel("Inherit from:"))
        self._inherit = QComboBox()
        self._inherit.addItem("(none)", userData=None)
        for name in self._inherit_sources:
            self._inherit.addItem(spectrum_display_name(name), userData=name)
            self._inherit.setItemData(
                self._inherit.count() - 1, name, Qt.ItemDataRole.ToolTipRole
            )
        self._scope.connect(
            self._inherit.currentIndexChanged, lambda _index: self._render_preview()
        )
        row.addWidget(self._inherit, stretch=1)
        row.addWidget(self._axis_button)
        self._build_native_controls(rows)

    def _apply_source_defaults(self, experiment: str | None) -> None:
        spec_type = self._last_type
        if experiment is not None and self.is_native_source:
            spec_type = self._experiment_types.get(experiment, spec_type)
        self._type.setCurrentText(spec_type)

    def _prepare_preview(
        self,
        dev_values: NDArray[np.float64],
        freqs: NDArray[np.float64],
        signals: NDArray[np.complex128],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.complex128]]:
        return drop_nan_traces(dev_values, freqs, signals)

    def _draw_preview_overlay(self, ax: Axes) -> None:
        """Draw the chosen inherit source's half/integer lines, as its picker does.

        The lines mark device positions: vertical on the original x axis,
        horizontal on y after transposing. The spectrum keeps its extent, so
        positions outside the displayed device range remain clipped.
        """
        source = self._inherit.currentData()
        if source is None:
            return
        flux_half, flux_int = self._inherit_sources[source]
        if self._transpose:
            extent = ax.get_ylim()
            ax.axhline(flux_half, color=HALF_FLUX_COLOR, linestyle="--", linewidth=1)
            ax.axhline(flux_int, color=INTEGER_FLUX_COLOR, linestyle="--", linewidth=1)
            ax.set_ylim(extent)
        else:
            extent = ax.get_xlim()
            ax.axvline(flux_half, color=HALF_FLUX_COLOR, linestyle="--", linewidth=1)
            ax.axvline(flux_int, color=INTEGER_FLUX_COLOR, linestyle="--", linewidth=1)
            ax.set_xlim(extent)

    def result_request(self) -> LoadRequest | None:
        """Return source, type, device and optional seed, or None if not ready."""
        source = self._source_options()
        if source is None:
            return None
        spec_type: SpecType = (
            "OneTone" if self._type.currentText() == "OneTone" else "TwoTone"
        )
        return LoadRequest(
            source.filepath,
            spec_type,
            source.device,
            self._inherit.currentData(),
            source.transpose_axes,
            source.selection,
        )
