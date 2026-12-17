"""Presentation-only controls for the J3 spectrum."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum
from functools import partial
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from qtpy import QtCore, QtWidgets

from zcu_tools.analysis.fluxdep.twotone_detect import (
    SourceDetection,
)
from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.plotting.fluxdep.palette import (
    TWOTONE_SOURCE1_COLOR,
    TWOTONE_SOURCE2_COLOR,
)
from zcu_tools.plotting.fluxdep.twotone import (
    TwoToneBackground,
    TwoTonePickDisplay,
    background_range,
)

from ._twotone_histogram import GrayBound, TwoToneHistogram
from .base import picker_object_name

_Range = tuple[float, float]
_MAX_CUT = 1e6
_BACKGROUND_LABELS: dict[TwoToneBackground, str] = {"mag": "Mag", "z": "|z|", "S": "S"}


class DetectionTab(IntEnum):
    """Index of each tab in the Detection dock, in processing order."""

    SIGNAL = 0
    SOURCE1 = 1
    SOURCE2 = 2
    DISPLAY = 3


@dataclass(frozen=True)
class TwoToneDisplaySettings:
    """Detached J3 background, per-background limits and overlay choices.

    provisional lists ranges derived without source criteria, which still
    adopt the source-specific defaults when the criteria arrive. sources is
    the visibility pair in source order; origin and erased control the grid.
    """

    background: TwoToneBackground
    ranges: dict[TwoToneBackground, _Range]
    provisional: set[TwoToneBackground]
    sources: tuple[bool, bool]
    origin: bool
    erased: bool


class TwoToneDisplayPanel(QtWidgets.QWidget):
    """Own view preferences and redraw without committing an Action.

    Place this widget in Display. Place `signal_background` and
    `signal_histogram` in Signal, and `source1_histogram` and `source2_histogram`
    in their source tabs. Place `erased_area` and `origin` in the footer.
    All share the same per-background gray ranges.
    """

    def __init__(
        self,
        scope: LifetimeScope,
        redraw: Callable[[], None],
        change_background: Callable[[], None],
        edit_threshold: Callable[[Literal[1, 2], float], None],
    ) -> None:
        """Redraw presentation changes and notify the caller of background switches.

        A source threshold release calls edit_threshold with source number
        and noise-unit value; the caller owns detector edits and Undo.
        """
        super().__init__()
        self._redraw = redraw
        self._change_background = change_background
        self._signal: TwoToneBackground = "z"
        self._ranges: dict[TwoToneBackground, _Range] = {}
        self._provisional_ranges: set[TwoToneBackground] = set()
        self._reset_on_detection: set[TwoToneBackground] = set()
        self._shown: (
            tuple[
                DetectionTab,
                TwoToneBackground,
                NDArray[np.float32] | None,
                SourceDetection | None,
            ]
            | None
        ) = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._background_buttons: list[
            dict[TwoToneBackground, QtWidgets.QPushButton]
        ] = []
        self.signal_background = self._background_row(scope, "signal")
        layout.addWidget(self._background_row(scope, "display"))
        self._source1 = _toggle(
            scope, redraw, "S1 points", "show_source1", checked=True
        )
        self._source2 = _toggle(
            scope, redraw, "S2 points", "show_source2", checked=True
        )
        sources = QtWidgets.QHBoxLayout()
        sources.addWidget(QtWidgets.QLabel("Points"))
        sources.addWidget(self._source1)
        sources.addWidget(self._source2)
        sources.addStretch()
        layout.addLayout(sources)
        self.erased_area = _toggle(
            scope, redraw, "Erased area", "show_erased", checked=False
        )
        self.origin = _toggle(scope, redraw, "Origin", "show_origin", checked=True)
        layout.addLayout(self._gray_fields(scope))
        self.signal_histogram = TwoToneHistogram(
            scope, "signal_histogram", self._change_current_limit
        )
        self.source1_histogram = TwoToneHistogram(
            scope,
            "source1_histogram",
            partial(self._set_limit, "z"),
            partial(edit_threshold, 1),
            threshold_color=TWOTONE_SOURCE1_COLOR,
        )
        self.source2_histogram = TwoToneHistogram(
            scope,
            "source2_histogram",
            partial(self._set_limit, "S"),
            partial(edit_threshold, 2),
            threshold_color=TWOTONE_SOURCE2_COLOR,
        )
        self._display_histogram = TwoToneHistogram(
            scope, "display_histogram", self._change_current_limit
        )
        layout.addWidget(self._display_histogram)
        for histogram in (self.signal_histogram, self._display_histogram):
            histogram.set_limits(None)
        self._show_limits()

    def _gray_fields(self, scope: LifetimeScope) -> QtWidgets.QHBoxLayout:
        gray = QtWidgets.QHBoxLayout()
        gray.addWidget(QtWidgets.QLabel("Gray"))
        self._fields = (QtWidgets.QLineEdit(), QtWidgets.QLineEdit())
        for bound, action, label in (
            (0, "gray_lower", "Gray lower"),
            (1, "gray_upper", "Gray upper"),
        ):
            field = self._fields[bound]
            field.setObjectName(picker_object_name(action))
            field.setAccessibleName(label)
            field.setToolTip(
                "Enter ordered limits from −1,000,000 to 1,000,000 in the histogram units."
            )
            field.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed
            )
            if bound == 1:
                gray.addWidget(QtWidgets.QLabel("to"))
            gray.addWidget(field, 1)
            scope.connect(field.editingFinished, lambda bound=bound: self._edit(bound))
        return gray

    def _background_row(self, scope: LifetimeScope, page: str) -> QtWidgets.QWidget:
        row, buttons = make_background_row(
            scope, page, self._signal, self._set_background
        )
        self._background_buttons.append(buttons)
        return row

    def cycle_background(self) -> None:
        """Cycle the shared Signal/Display background in button order (Mag, |z|, S)."""
        self._set_background(next_background(self._signal))

    def _set_background(self, signal: TwoToneBackground) -> None:
        if self._signal == signal:
            return
        self._signal = signal
        for buttons in self._background_buttons:
            buttons[signal].setChecked(True)
        self._change_background()

    def settings(self) -> TwoToneDisplaySettings:
        """Capture display preferences without retaining widgets or histograms."""
        return TwoToneDisplaySettings(
            self._signal,
            self._ranges.copy(),
            self._provisional_ranges.copy(),
            (self._source1.isChecked(), self._source2.isChecked()),
            self.origin.isChecked(),
            self.erased_area.isChecked(),
        )

    def restore_settings(self, settings: TwoToneDisplaySettings) -> None:
        """Restore detached preferences; the caller refreshes the current page."""
        self._signal = settings.background
        self._ranges = settings.ranges.copy()
        self._provisional_ranges = settings.provisional.copy()
        for buttons in self._background_buttons:
            buttons[self._signal].setChecked(True)
        for control, checked in (
            (self._source1, settings.sources[0]),
            (self._source2, settings.sources[1]),
            (self.origin, settings.origin),
            (self.erased_area, settings.erased),
        ):
            with QtCore.QSignalBlocker(control):
                control.setChecked(checked)

    def options(self, tab: DetectionTab, *, hide_points: bool) -> TwoTonePickDisplay:
        """Project this tab's background and source visibility without editing preferences.

        hide_points temporarily suppresses all point markers, regardless of tab.
        """
        signal: TwoToneBackground
        match tab:
            case DetectionTab.SIGNAL:
                signal, source1, source2 = self._signal, False, False
            case DetectionTab.SOURCE1:
                signal, source1, source2 = "z", True, False
            case DetectionTab.SOURCE2:
                signal, source1, source2 = "S", False, True
            case DetectionTab.DISPLAY:
                signal = self._signal
                source1, source2 = self._source1.isChecked(), self._source2.isChecked()
        return TwoTonePickDisplay(
            signal=signal,
            value_range=self._ranges.get(signal),
            show_source1=source1,
            show_source2=source2,
            show_points=not hide_points,
            show_origin=self.origin.isChecked(),
            show_erased=self.erased_area.isChecked(),
        )

    def project(
        self,
        tab: DetectionTab,
        signal: TwoToneBackground,
        values: NDArray[np.float32] | None,
        source: SourceDetection | None,
    ) -> None:
        """Update only this tab's histogram, with an empty distribution while pending.

        Supply the current background and, if available on this tab, its source
        criteria. Only source tabs display threshold and noise lines.
        """
        shown = self._shown
        if (
            shown is None
            or shown[:2] != (tab, signal)
            or shown[2] is not values
            or shown[3] is not source
        ):
            self._shown = (tab, signal, values, source)
            histogram = (
                self.signal_histogram,
                self.source1_histogram,
                self.source2_histogram,
                self._display_histogram,
            )[tab]
            criteria = (
                source if tab in (DetectionTab.SOURCE1, DetectionTab.SOURCE2) else None
            )
            histogram.set_distribution(
                values if values is not None else np.empty(0, dtype=np.float32),
                label=background_label(signal),
                threshold=criteria.threshold if criteria else math.nan,
                noise=criteria.noise_level if criteria else math.nan,
            )
        if values is not None:
            self._project_range(signal, values, source)
        self._show_limits()

    def _project_range(
        self,
        signal: TwoToneBackground,
        values: NDArray[np.float32],
        source: SourceDetection | None,
    ) -> None:
        if signal not in self._ranges:
            self._ranges[signal] = background_range(values, source)
            if source is None and signal != "mag":
                self._provisional_ranges.add(signal)
        if source is not None and (
            signal in self._reset_on_detection or signal in self._provisional_ranges
        ):
            self._ranges[signal] = background_range(values, source)
            self._reset_on_detection.discard(signal)
            self._provisional_ranges.discard(signal)

    def reset_source_range(self, signal: Literal["z", "S"]) -> None:
        """Restore gray defaults on the next projection with current source criteria."""
        self._reset_on_detection.add(signal)

    def cancel_pending_resets(self) -> None:
        """Drop deferred gray resets when their detector settings are superseded."""
        self._reset_on_detection.clear()

    def _show_limits(self) -> None:
        limits = self._ranges.get(self._signal)
        for field in self._fields:
            field.setEnabled(limits is not None)
        if limits is not None:
            for field, value in zip(self._fields, limits, strict=True):
                field.setText(f"{value:.9g}")
        self.signal_histogram.set_limits(limits)
        self._display_histogram.set_limits(limits)
        self.source1_histogram.set_limits(self._ranges.get("z"))
        self.source2_histogram.set_limits(self._ranges.get("S"))

    def _edit(self, bound: GrayBound) -> None:
        field = self._fields[bound]
        if not field.isModified():
            return
        try:
            value = float(field.text())
        except ValueError:
            self._show_limits()
            return
        self._change_current_limit(bound, value)

    def _change_current_limit(self, bound: GrayBound, value: float) -> None:
        self._set_limit(self._signal, bound, value)

    def _set_limit(
        self, signal: TwoToneBackground, bound: GrayBound, value: float
    ) -> None:
        lower, upper = self._ranges[signal]
        candidate = (value, upper) if bound == 0 else (lower, value)
        if (
            not math.isfinite(value)
            or abs(value) > _MAX_CUT
            or candidate[0] > candidate[1]
        ):
            self._show_limits()
            return
        self._reset_on_detection.discard(signal)
        self._provisional_ranges.discard(signal)
        self._ranges[signal] = candidate
        self._show_limits()
        self._redraw()


def make_background_row(
    scope: LifetimeScope,
    page: str,
    current: TwoToneBackground,
    change: Callable[[TwoToneBackground], None],
) -> tuple[QtWidgets.QWidget, dict[TwoToneBackground, QtWidgets.QPushButton]]:
    """Build the Mag/|z|/S radio buttons under the given picker name prefix.

    Check current initially and notify change with the clicked mode. The
    returned button mapping lets the caller project mode changes from hotkeys.
    """
    row = QtWidgets.QWidget()
    layout = QtWidgets.QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(QtWidgets.QLabel("Background (V)"))
    group = QtWidgets.QButtonGroup(row)
    buttons: dict[TwoToneBackground, QtWidgets.QPushButton] = {}
    for signal, label in _BACKGROUND_LABELS.items():
        button = QtWidgets.QPushButton(label)
        button.setObjectName(picker_object_name(f"{page}_background_{signal.lower()}"))
        button.setCheckable(True)
        button.setChecked(signal == current)
        button.setMaximumWidth(48)
        group.addButton(button)
        layout.addWidget(button)
        scope.connect(button.clicked, partial(change, signal))
        buttons[signal] = button
    layout.addStretch()
    return row, buttons


def next_background(signal: TwoToneBackground) -> TwoToneBackground:
    """Return the next background in Mag, |z|, S cycle order."""
    signals = tuple(_BACKGROUND_LABELS)
    return signals[(signals.index(signal) + 1) % len(signals)]


def background_label(signal: TwoToneBackground) -> str:
    """Label the histogram in the selected background's units."""

    unit = "a.u." if signal == "mag" else "σ"
    return f"{_BACKGROUND_LABELS[signal]} ({unit})"


def _toggle(
    scope: LifetimeScope,
    redraw: Callable[[], None],
    text: str,
    action: str,
    *,
    checked: bool,
) -> QtWidgets.QCheckBox:
    control = QtWidgets.QCheckBox(text)
    control.setObjectName(picker_object_name(action))
    control.setChecked(checked)
    scope.connect(control.toggled, redraw)
    return control
