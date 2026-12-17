"""Fluxdep type and alignment source controls over the shared chooser."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from matplotlib.axes import Axes
from numpy.typing import NDArray
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from zcu_tools.analysis.fluxdep.line_picker import HALF_FLUX_COLOR, INTEGER_FLUX_COLOR
from zcu_tools.analysis.spectrum import drop_nan_traces
from zcu_tools.datafile import Container
from zcu_tools.gui.app.analysis_project import spectrum_display_name
from zcu_tools.gui.app.analysis_project.native import NativeSpectrumSelection
from zcu_tools.gui.app.analysis_project.native_dialog import (
    DeviceChoices,
    NativeSpectrumDialog,
)
from zcu_tools.gui.app.fluxdep.state import SpecType
from zcu_tools.gui.widgets.load_dialog import LoadLocation


class LoadRequest(NamedTuple):
    """Exact file path, tooling type, device, alignment source and native choice.

    device is the trimmed name for either format. alignment_source is the
    identity to follow, or None. transpose_axes applies only to Labber;
    selection names the native variable and axis, or is None for Labber.
    """

    filepath: str
    spec_type: SpecType
    device: str
    alignment_source: str | None
    transpose_axes: bool
    selection: NativeSpectrumSelection | None


@dataclass(frozen=True)
class SpectrumTypeChoices:
    """Native run classification and the fallback for unclassified spectra.

    experiments maps native run names accepted by Skip to their Spectrum Type.
    fallback is the Type selected for Labber or an unmapped run, typically the
    last accepted Type (TwoTone for a new window).
    """

    experiments: Mapping[str, SpecType]
    fallback: SpecType = "TwoTone"


class LoadSpectrumDialog(NativeSpectrumDialog):
    """Return a load request with fluxdep type and optional alignment source."""

    def __init__(
        self,
        alignment_sources: Mapping[str, tuple[float, float]],
        devices: DeviceChoices,
        parent: QWidget | None = None,
        *,
        types: SpectrumTypeChoices,
        recorded_device: Callable[[Container], str | None],
        location: LoadLocation | None = None,
    ) -> None:
        """Offer independent, aligned sources and caller-projected device options.

        alignment_sources maps eligible names to half/integer positions for preview.
        location restores a previous folder cursor or chooser directory without
        previewing. types supplies the run classification and Type fallback.
        devices supplies suggested names and the fallback Device text.
        recorded_device reads the scanned instrument from native files, or returns None.
        """
        self._alignment_sources = dict(alignment_sources)
        self._types = SpectrumTypeChoices(dict(types.experiments), types.fallback)
        super().__init__(
            devices,
            frozenset(types.experiments),
            parent,
            recorded_device=recorded_device,
            location=location,
        )

    def _build_options(self, rows: QVBoxLayout) -> None:
        row = QHBoxLayout()
        rows.addLayout(row)
        row.addWidget(QLabel("Type:"))
        self._type = QComboBox()
        self._type.setObjectName("load.type")
        self._type.addItems(["OneTone", "TwoTone"])
        self._type.setCurrentText(self._types.fallback)
        row.addWidget(self._type)
        source_label = QLabel("Alignment source:")
        self._alignment_source = QComboBox()
        self._alignment_source.setObjectName("load.alignment_source")
        self._alignment_source.setAccessibleName(source_label.text())
        source_label.setBuddy(self._alignment_source)
        row.addWidget(source_label)
        self._alignment_source.addItem("None", userData=None)
        for name in self._alignment_sources:
            self._alignment_source.addItem(spectrum_display_name(name), userData=name)
            self._alignment_source.setItemData(
                self._alignment_source.count() - 1, name, Qt.ItemDataRole.ToolTipRole
            )
        self._scope.connect(
            self._alignment_source.currentIndexChanged,
            lambda _index: self._render_preview(),
        )
        row.addWidget(self._alignment_source, stretch=1)
        row.addWidget(self._axis_button)
        self._build_native_controls(rows)

    def _apply_source_defaults(self, experiment: str | None) -> None:
        spec_type = self._types.fallback
        if experiment is not None and self.is_native_source:
            spec_type = self._types.experiments.get(experiment, spec_type)
        self._type.setCurrentText(spec_type)

    def _prepare_preview(
        self,
        dev_values: NDArray[np.float64],
        freqs: NDArray[np.float64],
        signals: NDArray[np.complex128],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.complex128]]:
        return drop_nan_traces(dev_values, freqs, signals)

    def _draw_preview_overlay(self, ax: Axes) -> None:
        """Draw the chosen source's half/integer lines at its native positions.

        The lines mark device positions: vertical on the original x axis,
        horizontal on y after transposing. The spectrum keeps its extent, so
        positions outside the displayed device range remain clipped.
        """
        source = self._alignment_source.currentData()
        if source is None:
            return
        flux_half, flux_int = self._alignment_sources[source]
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
        """Return the requested file, type, device and source, or None if not ready."""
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
            self._alignment_source.currentData(),
            source.transpose_axes,
            source.selection,
        )
