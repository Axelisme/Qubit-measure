"""The Filter dock's ordered, individually checkable spectrum rows."""

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from qtpy import QtCore, QtWidgets

from zcu_tools.analysis.fluxdep.cross_selection import (
    CrossSelectionResult,
    CrossSelectionSpectrum,
)
from zcu_tools.gui.app.fluxdep.state import SpectrumEntry
from zcu_tools.gui.lifetime import LifetimeScope

from .base import picker_object_name


class FilterSpectra(QtWidgets.QWidget):
    """Keep checks by source name while projecting the current ordered point cloud."""

    def __init__(
        self,
        scope: LifetimeScope,
        *,
        change: Callable[[], None],
        hover: Callable[[str | None], None],
    ) -> None:
        """Call change after a check toggles and hover with the name or None on leave."""
        super().__init__()
        self._change = change
        self._hover = hover
        self._rows: dict[str, _SpectrumRow] = {}
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(QtWidgets.QLabel("Spectra (unchecked: hidden and not edited)"))
        scroll = QtWidgets.QScrollArea()
        scroll.setObjectName(picker_object_name("spectra"))
        scroll.setWidgetResizable(True)
        scroll.setMinimumHeight(60)
        content = QtWidgets.QWidget()
        self._layout = QtWidgets.QVBoxLayout(content)
        self._layout.setContentsMargins(3, 3, 3, 3)
        self._layout.setSpacing(2)
        self._layout.addStretch()
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)
        scope.add_cleanup(self._close_rows)

    def checked_names(self) -> tuple[str, ...]:
        """Return checked spectrum names in the current collection order."""
        return tuple(name for name, row in self._rows.items() if row.isChecked())

    def project(
        self,
        spectra: Sequence[CrossSelectionSpectrum],
        sources: Sequence[SpectrumEntry],
    ) -> None:
        """Update scan metadata and order; missing source metadata raises KeyError.

        Preserve checks for existing rows. Drop rows that no longer have points.
        """
        entries = {source.name: source for source in sources}
        current = {spectrum.name: spectrum for spectrum in spectra}
        if tuple(current) != tuple(self._rows):
            self._hover(None)
        for name in self._rows.keys() - current.keys():
            row = self._rows.pop(name)
            row.close_input()
            self._layout.removeWidget(row)
            row.hide()
            row.deleteLater()
        old = self._rows
        self._rows = {}
        for index, (name, spectrum) in enumerate(current.items()):
            row = old.get(name)
            if row is None:
                row = _SpectrumRow(name, self._change, self._hover)
            if self._layout.indexOf(row) != index:
                self._layout.insertWidget(index, row)
            row.project(spectrum, entries[name])
            self._rows[name] = row

    def show_counts(self, result: CrossSelectionResult) -> tuple[int, int]:
        """Update counts in row order and return (kept, total) across checked rows."""
        checked_kept = checked_total = 0
        for row, selected in zip(self._rows.values(), result.selected, strict=True):
            kept = int(np.count_nonzero(selected))
            row.show_counts(kept, selected.size)
            if row.isChecked():
                checked_kept += kept
                checked_total += selected.size
        return checked_kept, checked_total

    def _close_rows(self) -> None:
        for row in self._rows.values():
            row.close_input()


class _SpectrumRow(QtWidgets.QCheckBox):
    """A native keyboard-accessible checkbox with a two-line, full-row hit area."""

    def __init__(
        self, name: str, change: Callable[[], None], hover: Callable[[str | None], None]
    ) -> None:
        super().__init__()
        self._name = name
        self._hover = hover
        self._scope = LifetimeScope(self)
        self._scan = ""
        self._type = ""
        self._source = ""
        self.setObjectName(picker_object_name(f"spectrum_row.{name}"))
        self.setToolTip(name)
        self.setChecked(True)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.MinimumExpanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        self.setStyleSheet(
            "QCheckBox { padding: 4px 5px; }"
            "QCheckBox:hover { background: palette(alternate-base); border-radius: 4px; }"
        )
        self._scope.connect(self.toggled, change)
        self._scope.install_event_filter(self, self._pointer_event)

    def hitButton(self, pos: QtCore.QPoint | None) -> bool:
        return pos is not None and self.rect().contains(pos)

    def project(self, spectrum: CrossSelectionSpectrum, source: SpectrumEntry) -> None:
        fluxs = spectrum.grid_fluxs()
        self._scan = (
            f"{spectrum.freqs.min():.4g}–{spectrum.freqs.max():.4g} GHz,  "
            f"flux {fluxs.min():.2f}–{fluxs.max():.2f}"
        )
        self._type = source.spec_type
        path = Path(source.name)
        self._source = (path.parent.name if path.name == "data.h5" else path.name)[-6:]

    def show_counts(self, kept: int, total: int) -> None:
        text = f"{self._scan}\n{self._type} · {kept} of {total} points kept · …{self._source}"
        if self.text() != text:
            self.setText(text)

    def _pointer_event(
        self, _watched: QtCore.QObject | None, event: QtCore.QEvent | None
    ) -> bool:
        if event is not None:
            if event.type() == QtCore.QEvent.Type.Enter:
                self._hover(self._name)
            elif event.type() == QtCore.QEvent.Type.Leave:
                self._hover(None)
        return False

    def close_input(self) -> None:
        self._scope.close()
