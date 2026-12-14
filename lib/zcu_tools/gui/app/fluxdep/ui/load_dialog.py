"""Fluxdep Type/Inherit controls and alignment overlay over the shared chooser."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

from matplotlib.axes import Axes
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from zcu_tools.analysis.fluxdep.line_picker import HALF_FLUX_COLOR, INTEGER_FLUX_COLOR
from zcu_tools.gui.app.analysis_project import spectrum_display_name
from zcu_tools.gui.app.analysis_project.native import NativeSpectrumSelection
from zcu_tools.gui.app.analysis_project.native_dialog import (
    ONETONE_EXPERIMENTS,
    DeviceChoices,
    NativeSpectrumDialog,
)
from zcu_tools.gui.app.fluxdep.state import SpecType
from zcu_tools.gui.widgets.load_dialog import LoadLocation

_EXPERIMENT_TYPES: dict[str, SpecType] = dict.fromkeys(ONETONE_EXPERIMENTS, "OneTone")
_EXPERIMENT_TYPES.update(
    {
        "twotone/flux_dep": "TwoTone",
        "twotone/flux_dep/freq": "TwoTone",
        "TwoTone/flux": "TwoTone",
    }
)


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
        location: LoadLocation | None = None,
        last_type: SpecType = "TwoTone",
    ) -> None:
        """Offer seeded/aligned sources and caller-projected device options.

        inherit_sources maps names to half/integer positions for the preview.
        location restores a previous folder cursor or chooser directory without
        previewing. last_type is the fallback for files without a mapped run name.
        devices supplies the suggested names and initial Device text.
        """
        self._inherit_sources = dict(inherit_sources)
        self._last_type = last_type
        super().__init__(
            devices, frozenset(_EXPERIMENT_TYPES), parent, location=location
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
            spec_type = _EXPERIMENT_TYPES.get(experiment, spec_type)
        self._type.setCurrentText(spec_type)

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
        device = self.device_name()
        if device is None or not self._ok_button.isEnabled():
            return None
        selection = self.native_selection()
        if self.is_native_source and selection is None:
            return None
        spec_type: SpecType = (
            "OneTone" if self._type.currentText() == "OneTone" else "TwoTone"
        )
        return LoadRequest(
            self._filepath,
            spec_type,
            device,
            self._inherit.currentData(),
            self._transpose if not self.is_native_source else False,
            selection,
        )
