"""Keyboard focus and the shortcut and gesture card over the spectrum."""

from collections.abc import Callable
from html import escape

from PyQt6.QtGui import QAction
from qtpy import QtCore, QtGui, QtWidgets

from zcu_tools.gui.lifetime import LifetimeScope

from .base import picker_object_name


class SpectrumKeys:
    """Keep the spectrum shortcut bindings and their visible hints in sync."""

    def __init__(
        self, scope: LifetimeScope, editor: QtWidgets.QWidget, canvas: QtWidgets.QWidget
    ) -> None:
        """Route canvas shortcuts and show their help in the canvas corner.

        The editor owns editor-wide shortcuts. The scope removes the event
        filter and disconnects the callbacks before either widget is retired.
        """
        self._scope = scope
        self._editor = editor
        self._canvas = canvas
        self._commands: dict[str, Callable[[], None]] = {}
        self._hints: list[tuple[str, str]] = []
        self._card = QtWidgets.QLabel(canvas)
        self._card.setObjectName(picker_object_name("key_hints"))
        self._card.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._card.setStyleSheet(
            "QLabel { background: rgba(32, 32, 32, 225); color: white;"
            " border-radius: 6px; padding: 8px; }"
        )
        self._card.hide()
        canvas.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        # ADR-0067: Retiring the editor removes the canvas event filter.
        scope.install_event_filter(canvas, self._canvas_event)

    def bind(
        self,
        key: str,
        description: str,
        action: Callable[[], None],
        *,
        editor_wide: bool = False,
        floating_host: QtWidgets.QWidget | None = None,
    ) -> None:
        """Bind a Qt key sequence and list its effect on the help card.

        Canvas bindings do not intercept keys sent to fields. Editor-wide
        shortcuts keep Qt's normal ShortcutOverride behavior for text edits.
        For an editor-wide shortcut, pass the owned dock as floating_host to
        keep the shortcut active when that dock becomes a separate window.
        Leave description empty for a binding covered by a grouped hint.
        """
        sequence = QtGui.QKeySequence(key)
        if editor_wide:
            shortcut = QAction(self._editor)
            shortcut.setShortcut(sequence)
            shortcut.setShortcutContext(
                QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut
            )
            self._editor.addAction(shortcut)
            if floating_host is not None:
                floating_host.addAction(shortcut)
            # ADR-0067: Retiring the editor disconnects and disables the shortcut.
            self._scope.connect(shortcut.triggered, lambda: action())
            self._scope.add_cleanup(lambda: shortcut.setEnabled(False))
        else:
            self._commands[sequence.toString()] = action
        if description:
            self.hint(key, description)

    def hint(self, trigger: str, description: str) -> None:
        """Append a gesture or grouped key sequence to the visible help list."""
        self._hints.append((trigger, description))

    def show(self, *, visible: bool) -> None:
        """Show the current list at the upper right, or hide it."""
        if visible:
            rows = "".join(
                f"<tr><td><b>{escape(trigger)}</b></td><td>{escape(effect)}</td></tr>"
                for trigger, effect in self._hints
            )
            self._card.setText(f'<table cellspacing="5">{rows}</table>')
            self._card.adjustSize()
            self._place_card()
        self._card.setVisible(visible)

    def _canvas_event(
        self, _watched: QtCore.QObject | None, event: QtCore.QEvent | None
    ) -> bool:
        if event is None:
            return False
        kind = event.type()
        if kind == QtCore.QEvent.Type.Enter:
            focused = QtWidgets.QApplication.focusWidget()
            if not (isinstance(focused, QtWidgets.QLineEdit) and focused.isModified()):
                self._canvas.setFocus(QtCore.Qt.FocusReason.MouseFocusReason)
        elif kind == QtCore.QEvent.Type.MouseButtonPress:
            self._canvas.setFocus(QtCore.Qt.FocusReason.MouseFocusReason)
        elif kind == QtCore.QEvent.Type.Resize:
            self._place_card()
        elif isinstance(event, QtGui.QKeyEvent) and kind == QtCore.QEvent.Type.KeyPress:
            command = self._commands.get(
                QtGui.QKeySequence(event.keyCombination()).toString()
            )
            if command is not None:
                command()
                return True
        return False

    def _place_card(self) -> None:
        self._card.move(max(0, self._canvas.width() - self._card.width() - 10), 10)
        self._card.raise_()
