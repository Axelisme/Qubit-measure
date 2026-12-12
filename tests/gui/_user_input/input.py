"""Deliver real Qt events and visible combo/splitter gestures."""

from collections.abc import Callable, Generator
from contextlib import contextmanager

from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QCursor, QKeyEvent, QMouseEvent, QWheelEvent
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QSplitter,
    QStyle,
    QStyleOptionComboBox,
    QWidget,
)

from .selection import TabTarget, can_interact, is_live_widget, unique


def key_click(
    widget: QWidget,
    key: Qt.Key,
    modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
    text: str = "",
) -> None:
    """Press and release key on widget; text is the character it types, if any."""
    for kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
        QApplication.sendEvent(widget, QKeyEvent(kind, key, modifiers, text))


def type_text(widget: QWidget, text: str) -> None:
    """Type text into widget one digit or letter key at a time."""
    for char in text:
        key_click(widget, Qt.Key(ord(char.upper())), text=char)


def type_focused_text(
    window: QWidget, text: str, *, start: QWidget | None = None
) -> None:
    """Type into focus (or start), following a new editor opened by a key."""
    widget = window.focusWidget() if start is None else start
    if widget is None:
        raise LookupError("No focused input")
    for char in text:
        if not can_interact(widget):
            break
        focus = window.focusWidget()
        type_text(widget, char)
        QApplication.processEvents()
        next_focus = window.focusWidget()
        if next_focus is not None and next_focus is not focus:
            widget = next_focus


def mouse_click(
    widget: QWidget, at: QPoint, *, button: Qt.MouseButton = Qt.MouseButton.LeftButton
) -> None:
    """Press and release a mouse button at a widget-local point."""
    local = QPointF(at)
    screen = QPointF(widget.mapToGlobal(at))
    for kind, buttons in (
        (QEvent.Type.MouseButtonPress, button),
        (QEvent.Type.MouseButtonRelease, Qt.MouseButton.NoButton),
    ):
        QApplication.sendEvent(
            widget,
            QMouseEvent(
                kind, local, screen, button, buttons, Qt.KeyboardModifier.NoModifier
            ),
        )


def _pointer_target(window: QWidget, screen: QPoint) -> QWidget | None:
    if not can_interact(window):
        return None
    point = window.mapFromGlobal(screen)
    if not window.rect().contains(point):
        return None
    target = window.childAt(point) or window
    return target if can_interact(target) else None


def click_at(window: QWidget, screen: QPoint, *, button: Qt.MouseButton) -> None:
    """Click the usable hit target at a global point and flush owner events."""
    target = _pointer_target(window, screen)
    if target is not None:
        mouse_click(target, target.mapFromGlobal(screen), button=button)
    QApplication.processEvents()


@contextmanager
def hold_at(
    window: QWidget, screen: QPoint, *, button: Qt.MouseButton
) -> Generator[Callable[[tuple[int, int]], None]]:
    """Press at a global point, yield a move while held, and release on exit.

    No-op if the initial target is unusable. Moves stay on that target; release
    goes to the last delivered position even if the target lost visibility.
    """
    target = _pointer_target(window, screen)

    def move(point: tuple[int, int]) -> None:
        nonlocal screen
        if target is not None and can_interact(target):
            screen = QPoint(*point)
            mouse_move(target, screen, buttons=button)
            QApplication.processEvents()

    if target is None:
        yield move
        return
    try:
        _mouse_button_event(target, screen, button=button, pressed=True)
        QApplication.processEvents()
        yield move
    finally:
        if is_live_widget(target):
            _mouse_button_event(target, screen, button=button, pressed=False)
        QApplication.processEvents()


def drag_at(
    window: QWidget,
    start: QPoint,
    end: QPoint,
    *,
    button: Qt.MouseButton,
    modifiers: Qt.KeyboardModifier,
    before_release: Callable[[], None] | None = None,
) -> None:
    """Drag only if both global points are in the same usable target."""
    target = window.childAt(window.mapFromGlobal(start))
    if target is None or not can_interact(target):
        return
    if not target.visibleRegion().contains(target.mapFromGlobal(end)):
        return
    mouse_drag(
        target,
        start,
        end,
        button=button,
        modifiers=modifiers,
        before_release=before_release,
    )
    QApplication.processEvents()


def wheel_at(
    window: QWidget,
    screen: QPoint,
    *,
    steps: int,
    modifiers: Qt.KeyboardModifier,
) -> None:
    """Deliver vertical wheel notches to the usable hit target at screen."""
    target = _pointer_target(window, screen)
    if target is None:
        return
    QApplication.sendEvent(
        target,
        QWheelEvent(
            QPointF(target.mapFromGlobal(screen)),
            QPointF(screen),
            QPoint(),
            QPoint(0, steps * 120),
            Qt.MouseButton.NoButton,
            modifiers,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        ),
    )
    QApplication.processEvents()


def mouse_move(
    widget: QWidget,
    screen: QPoint,
    *,
    buttons: Qt.MouseButton = Qt.MouseButton.NoButton,
) -> None:
    """Deliver a pointer move at a global point with the given buttons held."""
    QApplication.sendEvent(
        widget,
        QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(widget.mapFromGlobal(screen)),
            QPointF(screen),
            Qt.MouseButton.NoButton,
            buttons,
            Qt.KeyboardModifier.NoModifier,
        ),
    )


def _mouse_button_event(
    widget: QWidget, screen: QPoint, *, button: Qt.MouseButton, pressed: bool
) -> None:
    QApplication.sendEvent(
        widget,
        QMouseEvent(
            QEvent.Type.MouseButtonPress if pressed else QEvent.Type.MouseButtonRelease,
            QPointF(widget.mapFromGlobal(screen)),
            QPointF(screen),
            button,
            button if pressed else Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        ),
    )


def click_tab(target: TabTarget) -> None:
    """Click a resolved tab and deliver Qt updates; unavailable tabs are no-ops."""
    bar, index = target.bar, target.index
    if can_interact(bar) and bar.isTabEnabled(index) and bar.isTabVisible(index):
        mouse_click(bar, bar.tabRect(index).center())
    QApplication.processEvents()


def mouse_hover(widget: QWidget, at: QPoint) -> None:
    """Move the pointer to a visible widget point and let Qt schedule hover."""
    # An offscreen file chooser can close without restoring window activation.
    # Qt only delivers its tooltip wake-up to the active window.
    if QApplication.activeWindow() is None:
        window = widget.window()
        if window is None:
            raise RuntimeError("Hover target has no window to activate")
        window.activateWindow()
        QApplication.processEvents()

    # Move the platform cursor, so Qt delivers mouse/enter events and owns
    # tooltip timing. Sending only a local move leaves its pointer elsewhere.
    target = widget.mapToGlobal(at)
    if QCursor.pos() == target:
        QCursor.setPos(target + QPoint(1, 0))
        QApplication.processEvents()
    QCursor.setPos(target)


def mouse_drag(
    widget: QWidget,
    start: QPoint,
    end: QPoint,
    *,
    button: Qt.MouseButton,
    modifiers: Qt.KeyboardModifier,
    before_release: Callable[[], None] | None = None,
) -> None:
    """Send press, move and release to a resolved widget at global points.

    With before_release, flush Qt events after the move and call it while the
    button is held; the release is sent even if that observer raises.
    """

    def send(
        kind: QEvent.Type,
        point: QPoint,
        changed: Qt.MouseButton,
        buttons: Qt.MouseButton,
    ) -> None:
        QApplication.sendEvent(
            widget,
            QMouseEvent(
                kind,
                QPointF(widget.mapFromGlobal(point)),
                QPointF(point),
                changed,
                buttons,
                modifiers,
            ),
        )

    send(QEvent.Type.MouseButtonPress, start, button, button)
    try:
        send(QEvent.Type.MouseMove, end, Qt.MouseButton.NoButton, button)
        if before_release is not None:
            QApplication.processEvents()
            before_release()
    finally:
        if is_live_widget(widget):
            send(QEvent.Type.MouseButtonRelease, end, button, Qt.MouseButton.NoButton)


def mouse_double_click(widget: QWidget, at: QPoint) -> None:
    """Send left click, double-click and release events at widget coordinates."""
    mouse_click(widget, at)
    for kind, buttons in (
        (QEvent.Type.MouseButtonDblClick, Qt.MouseButton.LeftButton),
        (QEvent.Type.MouseButtonRelease, Qt.MouseButton.NoButton),
    ):
        QApplication.sendEvent(
            widget,
            QMouseEvent(
                kind,
                QPointF(at),
                QPointF(widget.mapToGlobal(at)),
                Qt.MouseButton.LeftButton,
                buttons,
                Qt.KeyboardModifier.NoModifier,
            ),
        )


def choose_option(widget: QComboBox, value: str) -> None:
    """Choose an exact visible combo option in an already-usable widget.

    Missing/ambiguous value raises LookupError; disabled options are no-ops.
    Use real popup keys and close any popup even on failure."""
    index = unique(
        value,
        [i for i in range(widget.count()) if widget.itemText(i) == value],
        [widget.itemText(i) for i in range(widget.count())],
    )
    model = widget.model()
    if (
        model is None
        or not model.flags(model.index(index, widget.modelColumn()))
        & Qt.ItemFlag.ItemIsEnabled
    ):
        return
    # Editable combos reserve their center for text; only the arrow opens them.
    option = QStyleOptionComboBox()
    option.initFrom(widget)
    option.editable = widget.isEditable()
    style = widget.style()
    if style is None:
        raise RuntimeError("Combo has no style for its arrow geometry")
    arrow = style.subControlRect(
        QStyle.ComplexControl.CC_ComboBox,
        option,
        QStyle.SubControl.SC_ComboBoxArrow,
        widget,
    )
    mouse_click(widget, arrow.center())
    try:
        view = widget.view()
        if view is None:
            raise RuntimeError("Combo has no option view")
        viewport = view.viewport()
        if viewport is None:
            raise RuntimeError("Combo option view has no viewport")
        # The viewport paints the options and covers the view's visible region.
        if not can_interact(viewport):
            return
        key_click(view, Qt.Key.Key_Home)
        for _ in range(index):
            key_click(view, Qt.Key.Key_Down)
        key_click(view, Qt.Key.Key_Return)
    finally:
        popup = QApplication.activePopupWidget()
        if popup is not None:
            key_click(popup, Qt.Key.Key_Escape)
    QApplication.processEvents()


def drag_splitter(splitter: QSplitter, delta: int) -> None:
    """Drag the first splitter handle by delta logical pixels along its axis.

    A missing handle raises ValueError. Unusable handles or clipped endpoints
    are no-ops; the splitter must already have the requested widget type."""
    handle = splitter.handle(1)
    if handle is None:
        raise ValueError("Splitter has no handle")
    if not can_interact(handle):
        return
    start = handle.rect().center()
    end = start + (
        QPoint(delta, 0)
        if splitter.orientation() == Qt.Orientation.Horizontal
        else QPoint(0, delta)
    )
    if not splitter.rect().contains(handle.mapTo(splitter, end)):
        return
    for kind, point, button, buttons in (
        (
            QEvent.Type.MouseButtonPress,
            start,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
        ),
        (
            QEvent.Type.MouseMove,
            end,
            Qt.MouseButton.NoButton,
            Qt.MouseButton.LeftButton,
        ),
        (
            QEvent.Type.MouseButtonRelease,
            end,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
        ),
    ):
        QApplication.sendEvent(
            handle,
            QMouseEvent(
                kind,
                QPointF(point),
                QPointF(handle.mapToGlobal(point)),
                button,
                buttons,
                Qt.KeyboardModifier.NoModifier,
            ),
        )
    QApplication.processEvents()
