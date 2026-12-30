"""Movable brush and navigation controls shared by TwoTone and Filter."""

from collections.abc import Callable
from dataclasses import dataclass

from qtpy import QtCore, QtGui, QtWidgets

from zcu_tools.analysis.fluxdep.stroke import BrushMode
from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.plotting.fluxdep.palette import TWOTONE_ERASE_COLOR, TWOTONE_SELECT_COLOR

from ._spectrum_keys import SpectrumKeys
from ._spectrum_view import NavigationTool
from .base import bind_commit_slider, picker_object_name

_WIDTH_STEP = 2


@dataclass(frozen=True)
class SpectrumToolActions:
    """Editor callbacks; the toolbar itself never commits domain state.

    execute gates button actions and displays their errors. set_mode and
    choose_navigation choose the left-drag tool. reset_view restores whole
    bounds; undo and redo replay edits; erase_all and restore_all ignore mode.
    change_width sets a radius in logical pixels. preview_width redraws a
    width-dependent pointer if needed.
    """

    execute: Callable[[Callable[[], object]], None]
    set_mode: Callable[[BrushMode], None]
    choose_navigation: Callable[[NavigationTool], None]
    reset_view: Callable[[], None]
    undo: Callable[[], object]
    redo: Callable[[], object]
    erase_all: Callable[[], object]
    restore_all: Callable[[], object]
    change_width: Callable[[int], None]
    preview_width: Callable[[], None] | None = None


class SpectrumToolbar(QtWidgets.QToolBar):
    """Present the same controls, shortcuts and width-slider semantics in both editors."""

    def __init__(
        self,
        scope: LifetimeScope,
        keys: SpectrumKeys,
        actions: SpectrumToolActions,
        *,
        extra_gestures: tuple[tuple[str, str], ...] = (),
    ) -> None:
        """Build a toolbar for a QMainWindow, borrowing the editor's scope and keys.

        extra_gestures are page-specific (trigger, description) rows for Keys.
        Callbacks and projections use whole logical pixels (2–80).
        Call project to set the starting brush and after history or state changes.
        """
        super().__init__("Tools")
        self.setObjectName(picker_object_name("tools"))
        self.setMovable(True)
        # A floating toolbar is a top-level window and must be hidden on detach.
        scope.add_cleanup(self.hide)
        self._scope = scope
        self._actions = actions
        self._hidden_with_page = False
        self._erase = self._button(
            "Erase (E)", "erase", lambda: actions.set_mode("erase")
        )
        self._select = self._button(
            "Select (S)", "select", lambda: actions.set_mode("select")
        )
        zoom = self._button(
            "Zoom (Z)", "zoom", lambda: actions.choose_navigation("zoom")
        )
        pan = self._button("Pan (P)", "pan", lambda: actions.choose_navigation("pan"))
        reset = self._button("Reset view (Home)", "reset_view", actions.reset_view)
        _tint_selected_tool(self._erase, TWOTONE_ERASE_COLOR)
        _tint_selected_tool(self._select, TWOTONE_SELECT_COLOR)
        modes = QtWidgets.QButtonGroup(self)
        for button in (self._erase, self._select, zoom, pan):
            button.setCheckable(True)
            modes.addButton(button)
            self.addWidget(button)
        keys.bind("E", "Erase brush", self._erase.click)
        keys.bind("S", "Select brush", self._select.click)
        keys.bind("Z", "Zoom: drag a rectangle", zoom.click)
        keys.bind("P", "Pan: drag the view", pan.click)
        keys.bind("Home", "Reset to the whole spectrum", reset.click)
        self.addWidget(reset)
        self._add_width()
        self._add_edit_actions(keys, extra_gestures)

    def _add_width(self) -> None:
        self._width_label = QtWidgets.QLabel("Width")
        self._width = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self._width.setObjectName(picker_object_name("brush_width"))
        self._width.setAccessibleName("Brush width")
        self._width.setToolTip("Brush radius. Ctrl+wheel or [ and ] over the spectrum.")
        self._width.setRange(2, 80)
        self._width.setFixedWidth(76)
        self._width_value = QtWidgets.QLabel()
        self._width_value.setObjectName(picker_object_name("brush_radius"))
        self._width_label.setBuddy(self._width)
        for widget in (self._width_label, self._width, self._width_value):
            self.addWidget(widget)
        bind_commit_slider(
            self._scope,
            self._width,
            preview=self._preview_width,
            commit=self._commit_width,
        )

    def _add_edit_actions(
        self, keys: SpectrumKeys, extra_gestures: tuple[tuple[str, str], ...]
    ) -> None:
        self.addSeparator()
        self._undo = self._button("Undo (Ctrl+Z)", "undo", self._actions.undo)
        self._redo = self._button("Redo", "redo", self._actions.redo)
        self._redo.setToolTip("Redo (Ctrl+Shift+Z)")
        erase = self._button("Erase all", "erase_all", self._actions.erase_all)
        restore = self._button("Restore all", "restore_all", self._actions.restore_all)
        help_button = QtWidgets.QPushButton("Keys (F1)")
        help_button.setObjectName(picker_object_name("keys"))
        help_button.setCheckable(True)
        self._scope.connect(
            help_button.toggled, lambda visible: keys.show(visible=visible)
        )
        keys.bind(
            "Ctrl+Z",
            "Undo a selection or parameter edit",
            self._undo.click,
            editor_wide=True,
        )
        keys.bind(
            "Ctrl+Shift+Z",
            "Redo a selection or parameter edit",
            self._redo.click,
            editor_wide=True,
        )
        keys.bind("F1", "Show or hide this list", help_button.click, editor_wide=True)
        keys.hint("Left drag on spectrum", "Use the selected tool")
        keys.hint("Wheel", "Zoom about the pointer")
        keys.hint("Middle drag", "Pan the view")
        keys.hint("Ctrl+middle drag", "Zoom to a rectangle")
        for trigger, description in extra_gestures:
            keys.hint(trigger, description)
        keys.bind("[", "", lambda: self.step_width(-1))
        keys.bind("]", "", lambda: self.step_width(1))
        keys.hint("[ / ] or Ctrl+wheel", "Change brush width")
        for button in (self._undo, self._redo, erase, restore, help_button):
            self.addWidget(button)

    def project(
        self,
        mode: BrushMode,
        width: int,
        *,
        navigating: bool,
        can_undo: bool,
        can_redo: bool,
    ) -> None:
        """Show committed brush radius and history availability without emitting edits.

        When navigating, leave the currently selected navigation button checked.
        """
        with QtCore.QSignalBlocker(self._width):
            self._width.setValue(width)
        if not navigating:
            (self._select if mode == "select" else self._erase).setChecked(True)
        self._width_value.setText(f"{width} px")
        self._undo.setEnabled(can_undo)
        self._redo.setEnabled(can_redo)

    def set_page_active(self, *, active: bool) -> None:
        """Hide a floating toolbar with its editor's page; restore it on return.

        The editor's window, not the returning toolbar, takes the keyboard.

        Call on each page change. A docked toolbar already follows its page, and
        one the user hid stays hidden.
        """
        if active:
            if self._hidden_with_page:
                self._hidden_with_page = False
                self.show()
                # Showing a floating toolbar activates it and silences shortcuts.
                if (host := self.parentWidget()) and (window := host.window()):
                    window.activateWindow()
        elif self.isFloating() and not self.isHidden():
            self._hidden_with_page = True
            self.hide()

    def set_brush_enabled(self, *, enabled: bool) -> None:
        """Enable or disable Erase, Select and Width without affecting navigation."""
        for control in (
            self._erase,
            self._select,
            self._width_label,
            self._width,
            self._width_value,
        ):
            control.setEnabled(enabled)

    def step_width(self, steps: int) -> None:
        """Commit signed bracket or wheel steps if the width slider is enabled."""
        if self._width.isEnabled():
            self._width.setValue(self._width.value() + steps * _WIDTH_STEP)

    def visible_width(self, committed_width: int) -> int:
        """Return the radius in toolbar units, including tentative slider moves."""
        return (
            self._width.sliderPosition()
            if self._width.isSliderDown()
            else committed_width
        )

    def _commit_width(self, value: int) -> None:
        self._width_value.setText(f"{value} px")
        self._actions.change_width(value)

    def _preview_width(self, value: int) -> None:
        self._width_value.setText(f"{value} px")
        if self._actions.preview_width is not None:
            self._actions.preview_width()

    def _button(
        self, text: str, suffix: str, run: Callable[[], object]
    ) -> QtWidgets.QPushButton:
        button = QtWidgets.QPushButton(text)
        button.setObjectName(picker_object_name(suffix))
        self._scope.connect(button.clicked, lambda: self._actions.execute(run))
        return button


def _tint_selected_tool(button: QtWidgets.QPushButton, color: str) -> None:
    red, green, blue, _ = QtGui.QColor(color).getRgb()
    button.setStyleSheet(
        "QPushButton:checked:enabled {"
        f" background-color: rgba({red}, {green}, {blue}, 70);"
        f" border: 1px solid {color}; border-radius: 3px; }}"
    )
