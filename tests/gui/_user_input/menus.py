"""Deliver real input inside blocking Qt menus and external file choosers."""

import logging
from collections.abc import Callable
from pathlib import Path

from PyQt6.QtCore import QEvent, QObject, QPoint, Qt, QTimer
from PyQt6.QtGui import QContextMenuEvent
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QMenu,
    QWidget,
)
from zcu_tools.gui.lifetime import LifetimeScope

from . import observing
from .input import key_click, mouse_click
from .selection import unique


def dismiss_menus() -> None:
    """Press Escape until Qt has no active popup menu."""
    while isinstance(menu := QApplication.activePopupWidget(), QMenu):
        key_click(menu, Qt.Key.Key_Escape)


def select_menu_path(path: tuple[str, ...]) -> None:
    """Click exact visible action captions starting at the active popup menu.

    Missing/ambiguous actions or non-submenu intermediate entries raise
    LookupError. Disabled actions dismiss menus without invoking the action.
    """
    for index, caption in enumerate(path):
        menu = QApplication.activePopupWidget()
        if not isinstance(menu, QMenu):
            raise LookupError(f"No visible popup menu for {caption!r}")
        actions = [a for a in menu.actions() if a.isVisible()]
        action = unique(
            caption,
            [a for a in actions if a.text() == caption],
            [a.text() for a in actions],
        )
        if not action.isEnabled():
            dismiss_menus()
            return
        if index < len(path) - 1 and action.menu() is None:
            raise LookupError(f"{caption!r} is not a submenu")
        mouse_click(menu, menu.actionGeometry(action).center())
        if index < len(path) - 1:
            key_click(menu, Qt.Key.Key_Right)
            QApplication.processEvents()
        # Let the final click unwind QMenu.exec before deferred deletions.
        # Commands may retire their action and control synchronously.


def visit_menu(open_menu: Callable[[], None], visit: Callable[[], None]) -> None:
    """Deliver visit inside the opener's Qt loop; propagate failures after unwind."""
    errors: list[Exception] = []

    def choose() -> None:
        try:
            visit()
        except (LookupError, RuntimeError, ValueError, TypeError, OSError) as error:
            # Return Qt callback failures to the scenario after exec unwinds.
            errors.append(error)
            dismiss_menus()

    def timed_out() -> None:
        errors.append(TimeoutError("Blocking menu input delivery did not finish"))
        dismiss_menus()

    watchdog = QTimer()
    watchdog.setSingleShot(True)
    watchdog.timeout.connect(timed_out)
    watchdog.start(30_000)
    QTimer.singleShot(0, choose)
    try:
        open_menu()
    finally:
        watchdog.stop()
    if errors:
        raise errors[0]


def invoke_context_action(
    target: QWidget, point: QPoint, action: str, evidence: Path | None
) -> None:
    """Deliver a context-menu choice at a guarded target; unwind before raising."""
    errors: list[Exception] = []

    def choose() -> None:
        try:
            if evidence is not None:
                menu = QApplication.activePopupWidget()
                if not isinstance(menu, QMenu):
                    raise LookupError("No visible context menu")
                observing.screenshot(menu, evidence)
            select_menu_path((action,))
        except (LookupError, RuntimeError, ValueError, TypeError) as error:
            errors.append(error)
            dismiss_menus()

    def timed_out() -> None:
        errors.append(TimeoutError("Context menu delivery did not finish"))
        dismiss_menus()

    watchdog = QTimer()
    watchdog.setSingleShot(True)
    watchdog.timeout.connect(timed_out)
    watchdog.start(30_000)
    QTimer.singleShot(0, choose)
    try:
        QApplication.sendEvent(
            target,
            QContextMenuEvent(
                QContextMenuEvent.Reason.Mouse, point, target.mapToGlobal(point)
            ),
        )
        QApplication.processEvents()
    finally:
        watchdog.stop()
        dismiss_menus()
    if errors:
        raise errors[0]


def deliver_file_choice(
    opener: QWidget,
    open_chooser: Callable[[], None],
    fill_chooser: Callable[[QFileDialog], None],
) -> None:
    """Fill a newly shown modal of the opener's window during its nested Qt loop.

    Call open_chooser to activate opener. Pass only its matching QFileDialog to
    fill_chooser. Dismiss that dialog on failure and raise after the loop unwinds.
    """
    app = QApplication.instance()
    if app is None:
        raise RuntimeError("File chooser input requires a QApplication")
    owner = opener.window()
    already_visible = {
        widget
        for widget in QApplication.topLevelWidgets()
        if isinstance(widget, QFileDialog) and widget.isVisible()
    }
    dialog: QFileDialog | None = None
    errors: list[Exception] = []
    scope = LifetimeScope()
    delivery = QTimer()
    delivery.setSingleShot(True)
    watchdog = QTimer()
    watchdog.setSingleShot(True)

    def arm_delivery(watched: QObject | None, event: QEvent | None) -> bool:
        nonlocal dialog
        if (
            dialog is None
            and event is not None
            and event.type() == QEvent.Type.Show
            and isinstance(watched, QFileDialog)
            and watched not in already_visible
            and watched.isModal()
            and (parent := watched.parentWidget()) is not None
            and parent.window() is owner
        ):
            dialog = watched
            # Let Qt finish showing the dialog before delivering input.
            delivery.start(0)
        return False

    def dismiss() -> None:
        if dialog is not None and QApplication.activeModalWidget() is dialog:
            key_click(dialog, Qt.Key.Key_Escape)

    def choose() -> None:
        try:
            if dialog is None or QApplication.activeModalWidget() is not dialog:
                raise LookupError("No visible Qt file chooser")
            fill_chooser(dialog)
        except Exception as error:
            # Keep exceptions out of this Qt slot; the caller gets them after unwind.
            logging.exception("File chooser input delivery failed")
            errors.append(error)
            dismiss()

    def timed_out() -> None:
        errors.append(TimeoutError("File chooser input delivery did not finish"))
        dismiss()

    try:
        scope.connect(delivery.timeout, choose)
        scope.connect(watchdog.timeout, timed_out)
        scope.add_cleanup(delivery.stop)
        scope.add_cleanup(watchdog.stop)
        scope.install_event_filter(app, arm_delivery)
        watchdog.start(30_000)
        open_chooser()
    finally:
        scope.close()
    if errors:
        raise errors[0]
    if dialog is None:
        raise LookupError("No visible Qt file chooser")
