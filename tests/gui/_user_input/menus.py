"""Deliver real input inside blocking Qt menus and external file choosers."""

import logging
import os
from collections.abc import Callable
from pathlib import Path

from PyQt6.QtCore import QEvent, QObject, QPoint, Qt, QTimer
from PyQt6.QtGui import QContextMenuEvent, QKeySequence
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QMenu,
    QWidget,
)
from zcu_tools.gui.lifetime import LifetimeScope

from .._observations import MenuActionObservation
from . import observing
from .input import key_click, mouse_click
from .selection import is_live_widget, on_screen, unique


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
            # Closing a menu whose show events are still queued leaves no active window.
            QApplication.processEvents()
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


def popup_actions() -> tuple[MenuActionObservation, ...]:
    """Snapshot the active popup's visible entries in order; no popup raises."""
    menu = QApplication.activePopupWidget()
    if not isinstance(menu, QMenu):
        raise LookupError("No visible popup menu")
    return tuple(
        MenuActionObservation(
            a.text(),
            a.isEnabled(),
            a.isChecked(),
            a.objectName(),
            a.shortcut().toString(QKeySequence.SequenceFormat.NativeText),
        )
        for a in menu.actions()
        if a.isVisible() and not menu.actionGeometry(a).isEmpty()
    )


def context_actions(
    target: QWidget, point: QPoint, evidence: Path | None
) -> tuple[MenuActionObservation, ...]:
    """Open target's context menu at point, snapshot its entries and close it."""
    entries: tuple[MenuActionObservation, ...] = ()

    def observe() -> None:
        nonlocal entries
        entries = popup_actions()
        _capture_popup(evidence)
        dismiss_menus()

    visit_menu(lambda: _open_context_menu(target, point), observe)
    return entries


def invoke_context_action(
    target: QWidget, point: QPoint, action: str, evidence: Path | None
) -> None:
    """Deliver a context-menu choice at a guarded target; unwind before raising."""

    def choose() -> None:
        _capture_popup(evidence)
        select_menu_path((action,))

    visit_menu(lambda: _open_context_menu(target, point), choose)


def _capture_popup(evidence: Path | None) -> None:
    if evidence is None:
        return
    menu = QApplication.activePopupWidget()
    if not isinstance(menu, QMenu):
        raise LookupError("No visible context menu")
    observing.screenshot(menu, evidence)


def _open_context_menu(target: QWidget, point: QPoint) -> None:
    QApplication.sendEvent(
        target,
        QContextMenuEvent(
            QContextMenuEvent.Reason.Mouse, point, target.mapToGlobal(point)
        ),
    )
    QApplication.processEvents()
    dismiss_menus()


def deliver_file_choice(
    chooser_title: str,
    open_chooser: Callable[[], None],
    fill_chooser: Callable[[QFileDialog, Callable[[], None]], None],
) -> None:
    """Run open_chooser and call fill_chooser once on a new active QFileDialog.

    Only a previously hidden chooser with the exact, unique chooser_title can
    match, with or without a parent. Call the fill callback's second argument
    after pumping events to raise if the chooser stopped being active. The fill
    callback must finish input or raise. Cancel only the matched chooser on
    failure. Propagate input errors, LookupError for missing or unfinished
    delivery, or TimeoutError after 30 seconds pending, once open_chooser
    returns. An unrelated modal is not dismissed and can delay that return.
    """
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        raise RuntimeError("File chooser input requires a QApplication")
    _FileChoiceDelivery(chooser_title, fill_chooser).run(app, open_chooser)


def require_listable(dialog: QFileDialog, path: Path) -> None:
    """Raise ValueError if path is in a dot directory that dialog is not in.

    Qt may never list that folder, and then Open stays disabled.
    """
    shown = Path(dialog.directory().absolutePath())
    for folder in Path(os.path.abspath(path)).parents:
        if folder.name.startswith(".") and not shown.is_relative_to(folder):
            raise ValueError(
                f"{path} is inside hidden directory {folder}, but the chooser "
                f"shows {shown}; open it inside {folder} or use a visible path"
            )


class _FileChoiceDelivery:
    """Own the observer, timers and input outcome for one chooser invocation."""

    _interruption = "Chooser stopped being active during filename input"

    def __init__(
        self, title: str, fill: Callable[[QFileDialog, Callable[[], None]], None]
    ) -> None:
        self._title = title
        self._fill = fill
        self._already_visible = {
            widget
            for widget in QApplication.topLevelWidgets()
            if isinstance(widget, QFileDialog) and widget.isVisible()
        }
        self._dialog: QFileDialog | None = None
        self._started = False
        self._delivered = False
        self._error: Exception | None = None
        self._delivery = QTimer()
        self._delivery.setSingleShot(True)
        self._watchdog = QTimer()
        self._watchdog.setSingleShot(True)

    def run(self, app: QApplication, open_chooser: Callable[[], None]) -> None:
        scope = LifetimeScope()
        try:
            scope.connect(self._delivery.timeout, self._choose)
            scope.connect(self._watchdog.timeout, self._timed_out)
            scope.add_cleanup(self._delivery.stop)
            scope.add_cleanup(self._watchdog.stop)
            scope.install_event_filter(app, self._watch_chooser)
            self._watchdog.start(30_000)
            open_chooser()
        finally:
            scope.close()
            if not self._delivered:
                self._dismiss()
        if self._error is not None:
            raise self._error
        if self._dialog is None:
            raise LookupError(f"No visible Qt file chooser with title {self._title!r}")
        if not self._delivered:
            raise LookupError(
                f"Opener returned before file chooser input completed: {self._title!r}"
            )

    def _watch_chooser(self, watched: QObject | None, event: QEvent | None) -> bool:
        if event is None or self._error is not None or self._delivered:
            return False
        kind = event.type()
        if self._started:
            if watched is self._dialog and kind == QEvent.Type.WindowBlocked:
                # A covering modal can disappear in a nested loop before input resumes.
                self._error = LookupError(self._interruption)
                self._delivery.start(0)
            return False
        if (
            self._dialog is None
            and kind == QEvent.Type.Show
            and isinstance(watched, QFileDialog)
            and watched not in self._already_visible
            and watched.isModal()
            and watched.windowTitle() == self._title
        ):
            self._dialog = watched
        if (
            self._dialog is not None
            and watched is self._dialog
            and kind
            in (
                QEvent.Type.Show,
                QEvent.Type.WindowActivate,
                QEvent.Type.WindowUnblocked,
            )
        ):
            # Check readiness after Qt has processed the event.
            self._delivery.start(0)
        return False

    def _dismiss(self) -> None:
        dialog = self._dialog
        if dialog is not None and is_live_widget(dialog) and dialog.isVisible():
            # Escape would target the active modal, not necessarily this chooser.
            dialog.reject()

    @staticmethod
    def _ready(dialog: QFileDialog) -> bool:
        return QApplication.activeModalWidget() is dialog and on_screen(dialog)

    def _ensure_active(self) -> None:
        if self._error is not None:
            raise self._error
        if self._dialog is None or not self._ready(self._dialog):
            raise LookupError(self._interruption)

    def _choose(self) -> None:
        if self._error is not None:
            self._dismiss()
            return
        dialog = self._dialog
        if self._started or dialog is None or not self._ready(dialog):
            return
        self._started = True
        try:
            self._fill(dialog, self._ensure_active)
        except Exception as failure:
            # Keep exceptions out of this Qt slot; the caller gets them after unwind.
            logging.exception("File chooser input delivery failed")
            self._error = self._error or failure
            self._dismiss()
        else:
            if self._error is None:
                self._delivered = True
                self._watchdog.stop()

    def _timed_out(self) -> None:
        self._error = self._error or TimeoutError(
            "File chooser input delivery did not finish"
        )
        self._dismiss()
