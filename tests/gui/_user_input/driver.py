"""Select controls and apply user-facing component input policy."""

from collections.abc import Callable
from pathlib import Path

from PyQt6.QtCore import QPoint, QSize, Qt
from PyQt6.QtGui import QKeySequence
from PyQt6.QtWidgets import (
    QAbstractScrollArea,
    QApplication,
    QCalendarWidget,
    QCheckBox,
    QComboBox,
    QDateTimeEdit,
    QDialog,
    QFileDialog,
    QFormLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QScrollArea,
    QSplitter,
    QStyle,
    QStyleOptionButton,
    QTabBar,
    QTableView,
    QTableWidget,
    QToolTip,
    QTreeWidget,
    QWidget,
)

from .._qt_waits import qt_until
from .._observations import (
    DialogObservation,
    LegendObservation,
    ListRowObservation,
    MenuActionObservation,
    PlotLabelBoundsObservation,
    PlotObservation,
    ScrollObservation,
    StatusObservation,
    TableRowObservation,
    TabObservation,
    TextInputObservation,
    VisibleObservation,
    WidgetObservation,
)
from . import collections, input, menus, observing
from .input import key_click, mouse_click, mouse_double_click, type_text
from .selection import (
    LiveWidgetSnapshot,
    can_interact,
    display_text,
    is_live_widget,
    on_screen,
    unique,
)


class ComponentDriver:
    """Drive a shown window on its Qt owner thread without exposing its objects.

    Text selectors match exact visible captions (or form labels for input).
    ``object_name`` matches exact objectName, preferring on-screen matches.
    With no on-screen match it includes hidden widgets so availability can be
    observed. Multiple on-screen matches or multiple hidden-only matches remain
    ambiguous. Zero or multiple matches raise LookupError
    with candidate descriptions; supply exactly one selector. Operations on
    disabled, hidden, viewport-clipped, or modal-blocked widgets are no-ops.
    On-screen means a nonempty Qt visible region, not OS-level occlusion.
    Clicks and edits use
    mouse/key events, never button.click(), setText(), or application commands.
    The caller owns window/worker startup, completion waits and teardown.
    """

    def __init__(self, window: QWidget) -> None:
        self._window = window

    def _find(
        self, text: str | None, object_name: str | None, *, editable: bool = False
    ) -> QWidget:
        if (text is None) == (object_name is None):
            raise ValueError("Supply exactly one of text or object_name")
        snapshot = LiveWidgetSnapshot()
        widgets = snapshot.descendants(self._window, QWidget, include_root=True)
        candidates = []
        for widget in widgets:
            if editable and not isinstance(widget, QLineEdit):
                continue
            if object_name is not None:
                matches = widget.objectName() == object_name
            else:
                matches = snapshot.on_screen(widget) and (
                    (
                        self._field_label(widget, widgets, snapshot)
                        if editable
                        else display_text(widget)
                    )
                    == text
                )
            if matches:
                candidates.append(widget)
        if object_name is not None:
            visible_matches = [
                widget for widget in candidates if snapshot.on_screen(widget)
            ]
            if visible_matches:
                candidates = visible_matches
        descriptions = [
            f"{type(w).__name__}(objectName={w.objectName()!r}, text={display_text(w)!r})"
            for w in candidates
        ]
        return unique(text or object_name or "", candidates, descriptions)

    @staticmethod
    def _field_label(
        field: QWidget, widgets: list[QWidget], snapshot: LiveWidgetSnapshot
    ) -> str:
        for widget in widgets:
            if isinstance(widget, QLabel) and widget.buddy() is field:
                return widget.text()
            layout = widget.layout()
            if isinstance(layout, QFormLayout):
                label = layout.labelForField(field)
                if isinstance(label, QLabel) and snapshot.contains(label):
                    return label.text()
        return ""

    def resize_window(self, width: int, height: int) -> None:
        """Resize the shown window in logical pixels and flush its Qt layout.

        Hidden or modal-blocked windows are not resized. Nonpositive dimensions
        raise ValueError. Qt may enforce the window's minimum size.
        """
        if width <= 0 or height <= 0:
            raise ValueError("Window dimensions must be positive")
        if can_interact(self._window):
            self._window.resize(width, height)
        QApplication.processEvents()

    def close_window(self) -> None:
        """Request the shown window's normal Qt close, then flush owner events."""
        if can_interact(self._window):
            self._window.close()
        QApplication.processEvents()

    def click_at(
        self, x: int, y: int, *, button: Qt.MouseButton = Qt.MouseButton.LeftButton
    ) -> None:
        """Click the window's actual hit target at global logical coordinates.

        A point outside this window is a no-op, as is an unusable target.
        """
        window = self._window
        screen = QPoint(x, y)
        point = window.mapFromGlobal(screen)
        if can_interact(window) and window.rect().contains(point):
            target = window.childAt(point) or window
            if can_interact(target):
                mouse_click(target, target.mapFromGlobal(screen), button=button)
        QApplication.processEvents()

    def drag_at(self, start: tuple[int, int], end: tuple[int, int]) -> None:
        """Drag between global logical points on one visible, enabled hit target.

        Both endpoints must remain in that target. Covered or clipped targets
        are not driven. Delivers a left press, move and release, then flushes Qt.
        """
        start_point, end_point = QPoint(*start), QPoint(*end)
        target = self._window.childAt(self._window.mapFromGlobal(start_point))
        if target is None or not can_interact(target):
            return
        if not target.visibleRegion().contains(target.mapFromGlobal(end_point)):
            return
        input.mouse_drag(target, start_point, end_point)
        QApplication.processEvents()

    def window_size(self) -> QSize:
        """Read the shown window's client width/height in device-independent pixels.

        Return a detached QSize value, excluding the native window frame.
        A hidden window raises LookupError rather than supplying unseen geometry.
        This is an observation only; it never resizes the window.
        """
        if not is_live_widget(self._window) or not self._window.isVisible():
            raise LookupError("window is not visible")
        return self._window.size()

    def observe(
        self, text: str | None = None, *, object_name: str | None = None
    ) -> WidgetObservation:
        """Read one widget's display/availability/help; lookup errors fail fast."""
        widget = self._find(text, object_name)
        return observing.observe_widget(widget)

    def plot_inches(self, *, object_name: str) -> tuple[float, ...]:
        """Read the native Figure's logical size in inches from a visible canvas."""
        widget = self._find(None, object_name)
        if not on_screen(widget):
            raise LookupError("Canvas is not visible")
        return observing.plot_inches(widget)

    def colour_bounds(
        self, colour: str, *, object_name: str
    ) -> tuple[float, float, float, float]:
        """Read the widget-local logical-pixel bounds of an exact visible RGB colour."""
        widget = self._find(None, object_name)
        if not on_screen(widget):
            raise LookupError("Widget is not visible")
        return observing.colour_bounds(widget, colour)

    def image_center_colour(self, *, object_name: str) -> str:
        """Read the displayed QLabel raster's centre pixel as a hex RGB colour.

        Hidden/clipped labels raise LookupError; a label without a displayed
        raster raises ValueError. Other widget kinds raise TypeError.
        """
        widget = self._find(None, object_name)
        if not on_screen(widget):
            raise LookupError("Raster is not visible")
        return observing.image_center_colour(widget)

    def list_rows(self) -> tuple[ListRowObservation, ...]:
        """Observe rows intersecting visible QListWidget viewports in this window."""

        return observing.list_rows(self._window)

    def select_list_row(self, text: str) -> None:
        """Click the unique visible row with this exact rendered caption."""
        listing, item = self._visible_list_row(text)
        viewport = listing.viewport()
        assert viewport is not None
        mouse_click(viewport, listing.visualItemRect(item).center())

    def double_click_list_row(self, text: str) -> None:
        """Double-click the unique visible, enabled list row with exact caption.

        Raise LookupError for missing, ambiguous or clipped rows. Send real mouse
        events to the viewport and process their resulting Qt events.
        """
        listing, item = self._visible_list_row(text)
        viewport = listing.viewport()
        assert viewport is not None
        at = listing.visualItemRect(item).center()
        mouse_double_click(viewport, at)
        QApplication.processEvents()

    def _visible_list_row(self, text: str) -> tuple[QListWidget, QListWidgetItem]:
        snapshot = LiveWidgetSnapshot()
        matches: list[tuple[QListWidget, QListWidgetItem]] = []
        for listing in snapshot.descendants(self._window, QListWidget):
            if not can_interact(listing):
                continue
            viewport = listing.viewport()
            assert viewport is not None
            for index in range(listing.count()):
                item = listing.item(index)
                if (
                    item is not None
                    and item.text() == text
                    and viewport.rect().contains(listing.visualItemRect(item))
                ):
                    matches.append((listing, item))
        return unique(text, matches, [i.text() for _, i in matches])

    def _table_view(self, object_name: str) -> QTableView:
        table = self._find(None, object_name)
        if not isinstance(table, QTableView):
            raise TypeError(f"{object_name!r} is not a QTableView")
        return table

    def table_rows(self, *, object_name: str) -> tuple[TableRowObservation, ...]:
        """Observe rows intersecting the named QTableView viewport."""
        table = self._table_view(object_name)
        return collections.table_rows(table) if on_screen(table) else ()

    def click_table_cell(
        self, row: int, column: int, *, object_name: str, double_click: bool = False
    ) -> None:
        """Click a visible table cell at zero-based row and column without scrolling.

        Out-of-range indices raise IndexError; clipped and unavailable cells
        are not driven. Double click sends the native edit gesture.
        """
        collections.click_table_cell(
            self._table_view(object_name), row, column, double_click=double_click
        )

    def select_table_row(
        self, text: str, *, object_name: str, double_click: bool = False
    ) -> None:
        """Click the unique fully visible table cell with this exact caption.

        Disabled, hidden, clipped and modal-blocked tables cannot be clicked.
        The target must already be in the viewport; this does not auto-scroll.
        double_click sends the normal press/release followed by a double-click event.
        """
        table = self._find(None, object_name)
        if not isinstance(table, QTableWidget):
            raise TypeError(f"{object_name!r} is not a QTableWidget")
        if not can_interact(table):
            return
        collections.select_table_row(table, text, double_click=double_click)

    def drag_column(self, column: int, delta: int, *, object_name: str) -> None:
        """Drag a visible table/tree header's right boundary by delta pixels.

        column is a zero-based logical column. Hidden, disabled or clipped
        boundaries are not driven. A non-table selector raises TypeError;
        out-of-range columns raise IndexError. Resize mode is left unchanged.
        """
        table = self._find(None, object_name)
        if not isinstance(table, (QTableWidget, QTreeWidget)):
            raise TypeError(f"{object_name!r} is not a table or tree")
        collections.drag_column(table, column, delta)

    def edit_table_value(
        self, current: str, value: str, *, object_name: str, column: str
    ) -> None:
        """Edit the matching caption under a public header, using real keys."""
        table = self._find(None, object_name)
        if not isinstance(table, QTableWidget):
            raise TypeError(f"{object_name!r} is not a QTableWidget")
        if not can_interact(table):
            return
        columns = [
            index
            for index in range(table.columnCount())
            if (header := table.horizontalHeaderItem(index)) is not None
            and header.text() == column
        ]
        index = unique(column, columns, [str(index) for index in columns])
        viewport = table.viewport()
        assert viewport is not None
        items = [
            item
            for row in range(table.rowCount())
            if (item := table.item(row, index)) is not None
            and item.text() == current
            and viewport.visibleRegion().contains(table.visualItemRect(item))
        ]
        item = unique(current, items, [item.text() for item in items])
        mouse_click(viewport, table.visualItemRect(item).center())
        self.press_key(Qt.Key.Key_F2, object_name=object_name)
        widget = self._window.focusWidget()
        if not isinstance(widget, QLineEdit) or not can_interact(widget):
            raise RuntimeError("Table cell did not open a visible text editor")
        key_click(widget, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
        type_text(widget, value)
        key_click(widget, Qt.Key.Key_Return)
        QApplication.processEvents()

    def visible(self) -> VisibleObservation:
        """Snapshot all visible widgets for completion predicates with changing captions."""

        return observing.visible(self._window)

    def expand_tree(self, path: tuple[str, ...], *, object_name: str) -> None:
        """Expand an on-screen QTreeWidget row by clicking it then pressing Right.

        path is the exact root-to-row column-zero caption tuple, not model keys.
        Unseen captions are empty strings, never wildcards. A matched row whose
        column-zero click target is outside the visible viewport is a no-op.
        Only rows intersecting the viewport are candidates: collapsed ancestors,
        hidden rows and off-screen rows are not bypassed or scrolled into view.
        Missing/ambiguous trees or visible paths raise LookupError with candidates;
        a non-tree selector raises TypeError. Disabled, hidden or modal-blocked
        trees are no-ops. Already-expanded rows are left unchanged.
        """
        tree = self._find(None, object_name)
        if not isinstance(tree, QTreeWidget):
            raise TypeError(f"{object_name!r} is not a QTreeWidget")
        if not can_interact(tree):
            return
        collections.expand_tree(tree, path)

    def select_tree_row(self, path: tuple[str, ...], *, object_name: str) -> None:
        """Click a visible tree row's first column, giving it keyboard focus.

        Exact visible captions identify the path. Ancestors must already be
        expanded; disabled, hidden and viewport-clipped targets are not driven.
        Missing or ambiguous visible paths raise LookupError.
        """
        tree = self._find(None, object_name)
        if not isinstance(tree, QTreeWidget):
            raise TypeError(f"{object_name!r} is not a QTreeWidget")
        if not can_interact(tree):
            return
        collections.select_tree_row(tree, path)

    def edit_tree_value(
        self,
        path: tuple[str, ...],
        *,
        object_name: str,
        value: str,
        commit: bool = True,
    ) -> None:
        """Edit a visible tree row's Value cell using double-click and optional Enter.

        commit=False leaves the editor open for a later Enter or focus loss.

        path contains exact visible root-to-row captions, not model keys.
        object_name selects one QTreeWidget whose second column is Value.
        value is the text to type into its QLineEdit delegate. Missing or
        ambiguous trees/visible paths/editors raise LookupError; a non-tree
        target raises TypeError. The delegate must expose a QLineEdit.
        Disabled, hidden, clipped,
        modal-blocked or noneditable cells are no-ops. Ancestors must already
        be expanded; this method never scrolls or opens hidden rows.
        """
        tree = self._find(None, object_name)
        if not isinstance(tree, QTreeWidget):
            raise TypeError(f"{object_name!r} is not a QTreeWidget")
        if not can_interact(tree):
            return
        collections.edit_tree_value(tree, path, value=value, commit=commit)

    def click(
        self,
        text: str | None = None,
        *,
        object_name: str | None = None,
        double_click: bool = False,
    ) -> None:
        """Click a usable widget with real mouse events.

        Checkboxes use the style's indicator centre: a stretched checkbox's
        widget centre can be outside Qt's clickable label/indicator region.
        Other widgets use their rectangle centre. Availability rules are unchanged.
        """
        self._click_widget(self._find(text, object_name), double_click)
        QApplication.processEvents()

    @staticmethod
    def _click_widget(widget: QWidget, double_click: bool = False) -> None:
        if can_interact(widget):
            if isinstance(widget, QDateTimeEdit):
                editor = widget.findChild(QLineEdit)
                widget = editor
            point = widget.rect().center()
            if isinstance(widget, QCheckBox):
                option = QStyleOptionButton()
                option.initFrom(widget)
                option.text = widget.text()
                style = widget.style()
                assert style is not None
                point = style.subElementRect(
                    QStyle.SubElement.SE_CheckBoxIndicator, option, widget
                ).center()
            if double_click:
                mouse_double_click(widget, point)
            else:
                mouse_click(widget, point)

    def drag_splitter(self, delta: int, *, object_name: str) -> None:
        """Drag the first visible splitter handle by delta pixels along its axis.

        The splitter must have two or more children. Hidden/disabled handles and
        clipped drag endpoints are not driven. Non-splitters raise TypeError.
        """
        splitter = self._find(None, object_name)
        if not isinstance(splitter, QSplitter):
            raise TypeError(f"{object_name!r} is not a splitter")
        input.drag_splitter(splitter, delta)

    def expand_section(self, object_name: str) -> None:
        """Click a visible folded section title; leave an expanded title open.

        The caller must reveal the title first (including its ancestors and tab).
        Missing, clipped, disabled or non-fold titles fail rather than bypass UI.
        """
        title = self.observe(object_name=object_name)
        assert title.visible and title.enabled, object_name
        assert title.text.startswith(("\u25b8 ", "\u25be ")), title
        if title.text.startswith("\u25b8 "):
            self.click(object_name=object_name)
        assert self.observe(object_name=object_name).text.startswith("\u25be ")

    def click_tooltip(self, tooltip: str) -> None:
        """Click the unique on-screen control with this exact tooltip.

        Missing or ambiguous matches raise LookupError. Disabled, clipped or
        modal-blocked controls are no-ops, just as with caption-based click.
        """
        snapshot = LiveWidgetSnapshot()
        candidates = [
            widget
            for widget in snapshot.descendants(self._window, QWidget, include_root=True)
            if snapshot.on_screen(widget) and widget.toolTip() == tooltip
        ]
        widget = unique(tooltip, candidates, [w.objectName() for w in candidates])
        if can_interact(widget):
            mouse_click(widget, widget.rect().center())
        QApplication.processEvents()

    def _field_control(self, text: str | None, object_name: str | None) -> QWidget:
        if (text is None) == (object_name is None):
            raise ValueError("Supply exactly one of text or object_name")
        if text is not None:
            snapshot = LiveWidgetSnapshot()
            widgets = snapshot.descendants(self._window, QWidget, include_root=True)
            fields = [
                widget
                for widget in widgets
                if snapshot.on_screen(widget)
                and self._field_label(widget, widgets, snapshot) == text
            ]
            if fields:
                return unique(text, fields, [widget.objectName() for widget in fields])
        return self._find(text, object_name)

    def choose_option(
        self,
        text: str | None = None,
        value: str = "",
        *,
        object_name: str | None = None,
    ) -> None:
        """Choose an exact visible option caption using real combo keyboard events.

        Supply exactly one exact text/form-label or object_name selector. Missing
        or ambiguous widget/option captions raise LookupError; a non-combo target
        raises TypeError. Disabled, hidden, clipped or modal-blocked targets and
        disabled options are no-ops. value is a caption, never userData or index.
        No target is shown or scrolled into view. If activation does not open an
        interactable popup, selection stays unchanged. Popups close on failure.
        """
        widget = self._field_control(text, object_name)
        if not isinstance(widget, QComboBox):
            raise TypeError("choose_option requires QComboBox")
        if not can_interact(widget):
            return
        input.choose_option(widget, value)

    def invoke_context_action(
        self,
        text: str | None = None,
        action: str = "",
        *,
        object_name: str | None = None,
        evidence: Path | None = None,
        tree_path: tuple[str, ...] | None = None,
    ) -> None:
        """Open a control's context menu and click an exact visible action caption.

        Supply exactly one exact text/form-label or object_name selector. Missing/
        ambiguous captions raise LookupError. Unavailable widgets and disabled actions are no-ops. Hidden
        actions are not selected. Real context-menu/mouse events are delivered;
        actions and product handlers are never called directly. A scheduled menu
        delivery has a 30-second watchdog; all popup/callback failures are returned
        to the caller after closing the menu, never left in Qt's event loop.
        evidence optionally captures the visible popup before selecting the action.
        tree_path targets a visible QTreeWidget row instead of the control centre;
        missing/ambiguous paths raise LookupError and non-tree targets TypeError.
        """
        widget = self._field_control(text, object_name)
        if not can_interact(widget):
            return
        target = (
            widget.viewport() if isinstance(widget, QAbstractScrollArea) else widget
        )
        assert target is not None
        point = target.rect().center()
        if tree_path is not None:
            if not isinstance(widget, QTreeWidget):
                raise TypeError("Expected a tree for tree_path")
            item = unique(
                repr(tree_path),
                [
                    i
                    for i, path in collections.visible_tree_items(widget)
                    if path == tree_path
                ],
                [repr(path) for _, path in collections.visible_tree_items(widget)],
            )
            point = QPoint(
                widget.columnViewportPosition(0) + widget.columnWidth(0) // 2,
                widget.visualItemRect(item).center().y(),
            )
        if not target.visibleRegion().contains(point):
            return
        menus.invoke_context_action(target, point, action, evidence)

    def select_menu(self, opener: str, path: tuple[str, ...]) -> None:
        """Click opener and select exact captions in its blocking QMenu.

        A queued owner event delivers real mouse/key input inside QMenu.exec().
        Each caption must uniquely identify a visible action in that menu;
        missing/ambiguous captions raise LookupError after dismissing the menu.
        Disabled openers/actions are no-ops. Intermediate captions must be
        submenus. The 30-second watchdog guards the already-scheduled delivery,
        not menu performance. No QAction.trigger or target GUI patching is used.
        """
        if not path:
            raise ValueError("Supply a nonempty menu caption path")
        self._visit_menu(opener, lambda: menus.select_menu_path(path))

    def menu_actions(
        self, opener: str, *, evidence: Path | None = None
    ) -> tuple[MenuActionObservation, ...]:
        """Open a menu, snapshot its visible entries in order, then press Escape.

        Uses the same mouse delivery and watchdog as select_menu. Disabled
        openers return no entries. evidence captures the window and popup while
        expanded. Missing openers or popups raise LookupError.
        """
        entries: list[MenuActionObservation] = []

        def observe() -> None:
            menu = QApplication.activePopupWidget()
            if not isinstance(menu, QMenu):
                raise LookupError("No visible popup menu")
            entries.extend(
                MenuActionObservation(
                    a.text(),
                    a.isEnabled(),
                    a.objectName(),
                    a.shortcut().toString(QKeySequence.SequenceFormat.NativeText),
                )
                for a in menu.actions()
                if a.isVisible() and not menu.actionGeometry(a).isEmpty()
            )
            if evidence is not None:
                self.screenshot(evidence)
            menus.dismiss_menus()

        self._visit_menu(opener, observe)
        return tuple(entries)

    def _visit_menu(self, opener: str, visit: Callable[[], None]) -> None:
        button = self._find(opener, None)
        if not can_interact(button):
            return
        menus.visit_menu(lambda: self.click(opener), visit)

    def choose_file(
        self,
        opener: str,
        path: Path,
        *,
        chooser_title: str,
        evidence: Path | None = None,
    ) -> None:
        """Click opener by exact caption and select path with real keys and a click.

        The synchronous opener must show a new non-native modal QFileDialog with
        an exact, unique chooser_title (parent optional) and visible fileNameEdit.
        For a relative path, match cwd to its initial directory. Hidden parents are
        unsupported. Before clicking, a missing path raises FileNotFoundError and a
        non-file ValueError. Prefer on-screen opener matches. Unavailable openers
        are no-ops. If given, save evidence as PNG before typing (OSError on failure).
        Missing/ambiguous controls, no chooser or unfinished delivery raise LookupError.
        The 30-second watchdog raises TimeoutError after opener unwind. Failure
        cancels only the target; an unrelated modal can still block opener return.
        """
        if not path.exists():
            raise FileNotFoundError(path)
        if not path.is_file():
            raise ValueError(f"Not a file: {path}")
        snapshot = LiveWidgetSnapshot()
        matches = [
            w
            for w in snapshot.descendants(self._window, QWidget, include_root=True)
            if display_text(w) == opener
        ]
        candidates = [w for w in matches if snapshot.on_screen(w)] or matches
        button = unique(
            opener,
            candidates,
            [f"{type(w).__name__}(objectName={w.objectName()!r})" for w in candidates],
        )
        if not can_interact(button):
            return
        menus.deliver_file_choice(
            chooser_title,
            lambda: self._click_widget(button),
            lambda dialog, check: self._fill_chooser(dialog, path, evidence, check),
        )

    @staticmethod
    def _fill_chooser(
        dialog: QFileDialog,
        path: Path,
        evidence: Path | None,
        check: Callable[[], None],
    ) -> None:
        # Flush already-posted focus events so Ctrl+A reaches the filename field.
        QApplication.processEvents()
        check()
        chooser = ComponentDriver(dialog)
        if evidence is not None:
            chooser.screenshot(evidence)
            check()
        filename = chooser._find(None, "fileNameEdit", editable=True)
        if not can_interact(filename):
            raise LookupError("Qt file chooser filename is not available")
        mouse_click(filename, filename.rect().center())
        key_click(filename, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
        # Let QFileDialog's filesystem/completion events run between typed keys.
        for char in str(path):
            type_text(filename, char)
            QApplication.processEvents()
            check()
        # Only dismiss the completion popup belonging to this filename field.
        if (
            isinstance(filename, QLineEdit)
            and (completer := filename.completer()) is not None
            and (popup := QApplication.activePopupWidget()) is not None
            and completer.popup() is popup
        ):
            key_click(popup, Qt.Key.Key_Escape)
        check()
        chooser._click_widget(chooser._find("&Open", None))
        if not is_live_widget(dialog) or dialog.result() != QDialog.DialogCode.Accepted:
            raise LookupError("Qt file chooser did not accept the filename")

    def focused_input(self) -> WidgetObservation:
        """Observe the currently focused visible input without moving focus."""
        widget = self._window.focusWidget()
        if widget is None:
            raise LookupError("No focused input")
        return observing.observe_widget(widget)

    def text_input(self, *, object_name: str) -> TextInputObservation:
        """Observe a named line edit; hidden controls expose no text or hints.

        Raise TypeError for a control that is not a QLineEdit.
        """
        widget = self._find(None, object_name, editable=True)
        if not isinstance(widget, QLineEdit):
            raise TypeError("Expected a line edit")
        visible = on_screen(widget)
        return TextInputObservation(
            text=widget.text() if visible else "",
            focused=visible and widget.hasFocus(),
            read_only=widget.isReadOnly(),
            description=widget.accessibleDescription() if visible else "",
        )

    def enter_text(
        self,
        text: str | None = None,
        value: str = "",
        *,
        object_name: str | None = None,
        commit: bool = True,
    ) -> None:
        """Replace a visible line edit; commit with Enter unless commit=False."""
        widget = self._find(text, object_name, editable=True)
        if can_interact(widget):
            mouse_click(widget, widget.rect().center())
            key_click(widget, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
            if value == "":
                key_click(widget, Qt.Key.Key_Backspace)
            else:
                type_text(widget, value)
            if commit:
                key_click(widget, Qt.Key.Key_Return)
        QApplication.processEvents()

    def type_text(self, value: str, *, object_name: str | None = None) -> None:
        """Type into focus or start at a named control, following any new editor.

        A table may move keyboard focus to a cell editor on the first key.
        Unavailable inputs receive no keys. This never moves focus directly.
        """
        start = None if object_name is None else self._find(None, object_name)
        input.type_focused_text(self._window, value, start=start)

    def press_key(
        self,
        key: Qt.Key,
        text: str | None = None,
        *,
        object_name: str | None = None,
        modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
    ) -> None:
        """Send a real key with modifiers without assigning keyboard focus.

        With no selector, use the window's actual Qt focus, or the window when
        no child has focus. Otherwise, supply either text (a visible field label
        or caption) or object_name (an existing Qt objectName) to target a control.
        Tab uses Qt's normal focus traversal. Hidden, disabled and fully clipped
        targets are not driven. Process pending Qt events after the key.

        Raise ValueError if both selectors are supplied, or LookupError if a
        selector does not identify exactly one control.
        """
        widget = (
            self._window.focusWidget() or self._window
            if text is None and object_name is None
            else self._field_control(text, object_name)
        )
        if can_interact(widget):
            key_click(widget, key, modifiers)
        QApplication.processEvents()

    def open_calendar(self, *, object_name: str) -> None:
        """Click an enabled date edit's visible right-side calendar arrow.

        A date edit without calendarPopup raises ValueError. Other selectors
        raise TypeError. Hidden, disabled or clipped edits are not driven.
        """
        widget = self._find(None, object_name)
        if not isinstance(widget, QDateTimeEdit):
            raise TypeError(f"{object_name!r} is not a date edit")
        if not widget.calendarPopup():
            raise ValueError("Date edit has no calendar popup")
        if can_interact(widget):
            mouse_click(widget, QPoint(widget.width() - 8, widget.height() // 2))
        QApplication.processEvents()

    def choose_calendar_day(self, day: int) -> None:
        """Click a unique visible day number in the active calendar popup.

        day belongs to the displayed month. Missing/ambiguous visible day cells
        raise LookupError; no date or model state is assigned directly.
        """
        popup = QApplication.activePopupWidget()
        if popup is None:
            raise LookupError("No visible calendar popup")
        snapshot = LiveWidgetSnapshot()
        calendar = unique("calendar", snapshot.descendants(popup, QCalendarWidget), [])
        view = unique("calendar view", snapshot.descendants(calendar, QTableView), [])
        model = view.model()
        viewport = view.viewport()
        assert model is not None and viewport is not None
        cells = [
            model.index(row, column)
            for row in range(model.rowCount())
            for column in range(model.columnCount())
            if str(model.index(row, column).data()) == str(day)
            and viewport.visibleRegion().contains(
                view.visualRect(model.index(row, column))
            )
        ]
        cell = unique(f"day {day}", cells, [])
        mouse_click(viewport, view.visualRect(cell).center())
        QApplication.processEvents()

    def select_combo(self, value: str, *, object_name: str) -> None:
        """Select an exact combo-box option using keyboard events, if usable."""
        widget = self._find(None, object_name)
        if not isinstance(widget, QComboBox):
            raise TypeError(f"{object_name!r} is not a QComboBox")
        index = widget.findText(value)
        if index < 0:
            raise LookupError(f"{object_name!r} has no option {value!r}")
        model = widget.model()
        if model is None:
            raise RuntimeError("Combo box has no option model")
        selectable = [
            row
            for row in range(widget.count())
            if model.flags(model.index(row, widget.modelColumn()))
            & Qt.ItemFlag.ItemIsEnabled
            and model.flags(model.index(row, widget.modelColumn()))
            & Qt.ItemFlag.ItemIsSelectable
        ]
        if index not in selectable:
            raise ValueError(f"{value!r} is not selectable")
        if can_interact(widget):
            mouse_click(widget, widget.rect().center())
            popup = widget.view()
            assert popup is not None
            # QComboBox Home skips disabled headings; the popup view's Home does not.
            key_click(widget, Qt.Key.Key_Home)
            for _ in range(selectable.index(index)):
                key_click(popup, Qt.Key.Key_Down)
            key_click(popup, Qt.Key.Key_Return)
        QApplication.processEvents()

    def _tab_bar(self, caption: str) -> QTabBar:
        snapshot = LiveWidgetSnapshot()
        bars = [
            bar
            for bar in snapshot.descendants(self._window, QTabBar)
            if snapshot.on_screen(bar) and caption in self._tab_captions(bar)
        ]
        return unique(caption, bars, [repr(self._tab_captions(bar)) for bar in bars])

    @staticmethod
    def _tab_captions(bar: QTabBar) -> tuple[str, ...]:
        return tuple(bar.tabText(index) for index in range(bar.count()))

    def _tab(self, caption: str) -> tuple[QTabBar, int]:
        bar = self._tab_bar(caption)
        indices = [i for i in range(bar.count()) if bar.tabText(i) == caption]
        return bar, unique(caption, indices, [str(i) for i in indices])

    def select_tab(self, caption: str) -> None:
        """Click a uniquely named tab on a visible tab bar; ambiguity fails fast."""
        bar, index = self._tab(caption)
        if can_interact(bar) and bar.isTabEnabled(index) and bar.isTabVisible(index):
            mouse_click(bar, bar.tabRect(index).center())
        QApplication.processEvents()

    def tabs(self, caption: str) -> TabObservation:
        """Read the visible tab bar containing caption, without returning Qt objects."""
        bar = self._tab_bar(caption)
        return TabObservation(bar.tabText(bar.currentIndex()), self._tab_captions(bar))

    def hover_tab(self, caption: str, *, evidence: Path | None = None) -> str:
        """Hover a unique visible tab and read the resulting tooltip's displayed text."""
        bar, index = self._tab(caption)
        point = bar.tabRect(index).center()
        if (
            not can_interact(bar)
            or not bar.isTabVisible(index)
            or not bar.visibleRegion().contains(point)
            or bar.tabAt(point) != index
        ):
            raise LookupError(f"Tab {caption!r} is not visible for hover")
        expected = bar.tabToolTip(index)
        if not expected:
            raise LookupError(f"Tab {caption!r} has no tooltip")
        input.mouse_hover(bar, point)
        qt_until(
            lambda: QToolTip.isVisible() and QToolTip.text() == expected,
            label=f"tooltip after hovering {caption!r}",
        )
        shown = self.visible_tooltip(evidence=evidence)
        assert shown is not None
        return shown

    def visible_tooltip(self, *, evidence: Path | None = None) -> str | None:
        """Observe the currently displayed Qt tooltip without moving the pointer."""
        return observing.visible_tooltip(evidence=evidence)

    def status(self) -> StatusObservation:
        """Read the one visible status bar's message or selectable direct labels."""

        return observing.status(self._window)

    def dialog(self, title: str) -> "ComponentDriver":
        """Scope input and observations to the unique visible dialog titled title."""
        return ComponentDriver(observing.find_dialog(self._window, title))

    def dialogs(self) -> tuple[DialogObservation, ...]:
        """List visible descendant dialogs and their visible, nonempty widget text."""

        return observing.dialogs(self._window)

    def scroll_area(self, *, object_name: str) -> ScrollObservation:
        """Read a scroll area's visible scrollbar and content viewport size."""
        widget = self._find(None, object_name)
        if not isinstance(widget, QScrollArea):
            raise TypeError(f"{object_name!r} is not a QScrollArea")
        if not on_screen(widget):
            return ScrollObservation(vertical_scrollable=False, viewport_size=None)
        bar = widget.verticalScrollBar()
        viewport = widget.viewport()
        # A viewport filled by its content can have an empty visibleRegion.
        viewport_size = (
            (viewport.width(), viewport.height())
            if viewport is not None
            and is_live_widget(viewport)
            and viewport.isVisible()
            else None
        )
        return ScrollObservation(
            bar is not None and on_screen(bar) and bar.maximum() > bar.minimum(),
            viewport_size,
        )

    def legends(self) -> LegendObservation:
        """Read visible artist text only from visible matplotlib figure canvases."""

        return observing.legends(self._window)

    def plots(self) -> PlotObservation:
        """Read labels and visible stroked curves from shown matplotlib canvases.

        Hidden axes/canvases, transparent lines, empty paths and paths outside
        the displayed axes do not count. Counts describe public rendered artists,
        not acquisition results; use a PNG to review appearance and occlusion.
        """

        return observing.plots(self._window)

    def plot_point(self, x: float, y: float) -> tuple[int, int]:
        """Map a data point to logical screen pixels on the window's native plot.

        Requires exactly one visible native axes in this window. Raises
        LookupError if that axes cannot be resolved or the point falls outside
        the axes or is clipped by the canvas's visible region.
        """
        return observing.plot_point(self._window, x, y)

    def plot_label_bounds(self) -> tuple[PlotLabelBoundsObservation, ...]:
        """Read renderer bounds for nonempty visible ylabels on shown canvases.

        Call after a screenshot or Qt paint has rendered the current geometry.
        Coordinates share the canvas renderer's pixel space, not screen pixels.
        """

        return observing.plot_label_bounds(self._window)

    def screenshot(self, path: Path) -> Path:
        """Grab the window to caller-chosen PNG path, creating parent directories.

        Visible dialogs are grabbed separately beside it as ``<stem>-dialog-N.png``
        because top-level dialog windows are not included in QWidget.grab().
        Owned top-level main windows are saved as ``<stem>-window-N.png``.
        The active visible popup belonging to this window is saved separately as
        ``<stem>-popup.png``. Other windows' popups are never captured.
        Raises OSError if Qt cannot save any image.
        """

        return observing.screenshot(self._window, path)
