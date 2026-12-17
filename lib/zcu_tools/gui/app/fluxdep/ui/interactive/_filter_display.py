"""Display preferences and dock controls for the cross-spectrum editor."""

from collections.abc import Callable

import numpy as np
from qtpy import QtWidgets

from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.plotting.fluxdep.twotone import TwoToneBackground

from ._filter_background import FilterBackgroundFrame
from ._filter_spectra import FilterSpectra
from ._twotone_display import background_label, make_background_row, next_background
from ._twotone_histogram import GrayBound, TwoToneHistogram
from .base import picker_object_name


class FilterDisplay(QtWidgets.QDockWidget):
    """Keep Display preferences outside the Filter edit history.

    background identifies the active mode. kept/erased toggle marker groups;
    erased_area is a checkbox to place in the editor footer. The editor owns
    the layers and requests a frame when the mode changes.
    """

    def __init__(
        self,
        scope: LifetimeScope,
        spectra: FilterSpectra,
        *,
        change_background: Callable[[], None],
        redraw_gray: Callable[[], None],
        redraw_points: Callable[[], None],
        redraw_erased_area: Callable[[], None],
    ) -> None:
        """Place spectra below the histogram and scope all editor callbacks."""
        super().__init__("Display")
        self.setObjectName(picker_object_name("display"))
        self.setFeatures(
            self.DockWidgetFeature.DockWidgetMovable
            | self.DockWidgetFeature.DockWidgetFloatable
        )
        self._change_background = change_background
        self._redraw_gray = redraw_gray
        self.background: TwoToneBackground = "z"
        self._ranges: dict[TwoToneBackground, tuple[float, float]] = {}
        self._limits: tuple[float, float] | None = None
        content = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(content)
        row, self._buttons = make_background_row(
            scope, "filter", self.background, self._choose_background
        )
        layout.addWidget(row)
        points = QtWidgets.QHBoxLayout()
        points.addWidget(QtWidgets.QLabel("Points"))
        self.kept = _toggle(
            scope, "Kept", "show_kept_points", redraw_points, checked=True
        )
        self.erased = _toggle(
            scope, "Erased", "show_erased_points", redraw_points, checked=True
        )
        self.erased_area = _toggle(
            scope, "Erased area", "show_erased", redraw_erased_area
        )
        for control in (self.kept, self.erased):
            points.addWidget(control)
        points.addStretch()
        layout.addLayout(points)
        self._histogram = TwoToneHistogram(scope, "filter_histogram", self._set_limit)
        layout.addWidget(self._histogram)
        layout.addWidget(spectra, 1)
        self.setWidget(content)
        self.project(None)
        scope.add_cleanup(self.hide)
        scope.add_cleanup(self.redock)

    def cycle_background(self) -> None:
        """Select the next background as if its button had been pressed."""
        self._choose_background(next_background(self.background))

    def project(self, frame: FilterBackgroundFrame | None) -> None:
        """Show the current mode's histogram and gray handles; None clears them."""
        self._limits = (
            self._ranges.get(self.background, frame.limits)
            if frame is not None
            else None
        )
        self._histogram.set_distribution(
            frame.distribution if frame is not None else np.empty(0, dtype=np.float32),
            label=background_label(self.background),
        )
        self._histogram.set_limits(self._limits)

    def image_limits(
        self, frame: FilterBackgroundFrame
    ) -> dict[str, tuple[float, float]]:
        """Combine current TwoTone gray bounds with the unchanged OneTone limits."""
        shared = self._ranges.get(self.background, frame.limits)
        return {
            image.name: frame.one_tone.get(image.name, shared) for image in frame.images
        }

    def redock(self) -> None:
        """Return a floating Display dock to its owner when leaving the page."""
        if self.isFloating():
            self.setFloating(False)

    def _choose_background(self, signal: TwoToneBackground) -> None:
        if signal != self.background:
            self.background = signal
            self._buttons[signal].setChecked(True)
            self._change_background()

    def _set_limit(self, bound: GrayBound, value: float) -> None:
        if self._limits is None or not np.isfinite(value):
            return
        low, high = self._limits
        limits = (value, high) if bound == 0 else (low, value)
        self._limits = self._ranges[self.background] = limits
        self._histogram.set_limits(limits)
        self._redraw_gray()


def _toggle(
    scope: LifetimeScope,
    text: str,
    suffix: str,
    redraw: Callable[[], None],
    *,
    checked: bool = False,
) -> QtWidgets.QCheckBox:
    control = QtWidgets.QCheckBox(text)
    control.setObjectName(picker_object_name(suffix))
    control.setChecked(checked)
    scope.connect(control.toggled, redraw)
    return control
