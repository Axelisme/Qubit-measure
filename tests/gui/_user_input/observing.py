"""Read visible widget/plot state and capture caller-owned screenshot files."""

from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backend_bases import MouseEvent
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.collections import PathCollection
from PyQt6.QtCore import QPoint, QSize, Qt
from PyQt6.QtGui import QColor, QImage
from PyQt6.QtWidgets import (
    QAbstractButton,
    QAbstractScrollArea,
    QApplication,
    QComboBox,
    QDialog,
    QDockWidget,
    QLabel,
    QListWidget,
    QMainWindow,
    QStatusBar,
    QStyle,
    QStyleOptionComboBox,
    QTabBar,
    QTextEdit,
    QToolTip,
    QTreeWidget,
    QWidget,
)

from .._observations import (
    DialogObservation,
    LegendObservation,
    ListRowObservation,
    PlotAxesObservation,
    PlotLabelBoundsObservation,
    PlotObservation,
    ScrollObservation,
    StatusObservation,
    TabObservation,
    TreeRowObservation,
    VisibleObservation,
    WidgetObservation,
)
from .._qt_waits import qt_until
from . import collections, input
from .selection import (
    LiveWidgetSnapshot,
    can_interact,
    display_text,
    is_live_widget,
    on_screen,
    tab_captions,
    unique,
)


def _caption_fits(widget: QWidget) -> bool:
    if isinstance(widget, QComboBox):
        current_text = widget.currentText()
        advance = widget.fontMetrics().horizontalAdvance(current_text)
        option = QStyleOptionComboBox()
        # Native dialog children cannot expose QComboBox's protected initializer.
        option.initFrom(widget)
        option.editable = widget.isEditable()
        option.frame = widget.hasFrame()
        option.currentText = current_text
        option.currentIcon = widget.itemIcon(widget.currentIndex())
        option.iconSize = widget.iconSize()
        style = widget.style()
        if style is None:
            raise RuntimeError("Combo box has no Qt style")
        text_rect = style.subControlRect(
            QStyle.ComplexControl.CC_ComboBox,
            option,
            QStyle.SubControl.SC_ComboBoxEditField,
            widget,
        )
        return advance <= text_rect.width()
    if isinstance(widget, QLabel) and (widget.wordWrap() or "\n" in widget.text()):
        flags = Qt.TextFlag.TextWordWrap if widget.wordWrap() else Qt.TextFlag(0)
        bounds = widget.fontMetrics().boundingRect(
            widget.contentsRect(), flags, widget.text()
        )
        return (
            bounds.width() <= widget.contentsRect().width()
            and bounds.height() <= widget.contentsRect().height()
        )
    if isinstance(widget, (QAbstractButton, QLabel)):
        return (
            widget.fontMetrics().horizontalAdvance(widget.text())
            <= widget.contentsRect().width()
        )
    return True


def _observe_live_widget(widget: QWidget, *, shown: bool) -> WidgetObservation:
    checked = (
        widget.isChecked()
        if shown and isinstance(widget, QAbstractButton) and widget.isCheckable()
        else None
    )
    return WidgetObservation(
        kind=type(widget).__name__,
        text=display_text(widget) if shown else "",
        enabled=widget.isEnabled(),
        visible=shown,
        fully_visible=shown and widget.visibleRegion().contains(widget.rect()),
        object_name=widget.objectName(),
        top_level=shown and widget.isWindow(),
        tooltip=widget.toolTip() if shown else "",
        bounds=(
            widget.mapToGlobal(QPoint()).x(),
            widget.mapToGlobal(QPoint()).y(),
            widget.width(),
            widget.height(),
        )
        if shown
        else None,
        caption_fits=shown and _caption_fits(widget),
        checked=checked,
    )


def observe_widget(widget: QWidget) -> WidgetObservation:
    """Snapshot display/availability/help without exposing hidden widget contents."""
    return _observe_live_widget(widget, shown=on_screen(widget))


def window_size(window: QWidget) -> QSize:
    """Read the visible client size in logical pixels; hidden raises LookupError."""
    if not is_live_widget(window) or not window.isVisible():
        raise LookupError("window is not visible")
    return window.size()


def scroll_area(widget: QWidget) -> ScrollObservation:
    """Read visible scrollbar and viewport geometry; reject non-scroll areas."""
    if not isinstance(widget, QAbstractScrollArea):
        raise TypeError(f"{widget.objectName()!r} is not a scroll area")
    if not on_screen(widget):
        return ScrollObservation(vertical_scrollable=False, viewport_size=None)
    bar = widget.verticalScrollBar()
    viewport = widget.viewport()
    # A viewport filled by its content can have an empty visibleRegion.
    viewport_size = (
        (viewport.width(), viewport.height())
        if viewport is not None and is_live_widget(viewport) and viewport.isVisible()
        else None
    )
    return ScrollObservation(
        bar is not None and on_screen(bar) and bar.maximum() > bar.minimum(),
        viewport_size,
    )


def list_rows(window: QWidget) -> tuple[ListRowObservation, ...]:
    """Observe rows intersecting visible QListWidget viewports in this window."""
    snapshot = LiveWidgetSnapshot()
    rows: list[ListRowObservation] = []
    for listing in snapshot.descendants(window, QListWidget):
        if not snapshot.on_screen(listing):
            continue
        viewport = listing.viewport()
        assert viewport is not None
        for index in range(listing.count()):
            item = listing.item(index)
            if item is not None and listing.visualItemRect(item).intersects(
                viewport.rect()
            ):
                rows.append(
                    ListRowObservation(item.text(), item.toolTip(), item.isSelected())
                )
    return tuple(rows)


def visible(window: QWidget) -> VisibleObservation:
    """Snapshot all visible widgets for completion predicates with changing captions."""
    snapshot = LiveWidgetSnapshot()
    widgets: list[WidgetObservation] = []
    for widget in snapshot.descendants(window, QWidget, include_root=True):
        if not snapshot.on_screen(widget):
            continue
        widgets.append(_observe_live_widget(widget, shown=True))
        # Observing a widget (e.g. QStyle queries) can deliver DeferredDelete
        # to sibling widgets, so refresh Qt's live set before the next item.
        snapshot.refresh()
    tree_rows: list[TreeRowObservation] = []
    for tree in snapshot.descendants(window, QTreeWidget):
        if not snapshot.on_screen(tree):
            continue
        for item, path in collections.visible_tree_items(tree):
            if not snapshot.contains(tree):
                break
            tree_rows.append(
                TreeRowObservation(
                    tree.objectName(),
                    path,
                    collections.tree_columns(tree, item),
                    item.isExpanded(),
                )
            )
        snapshot.refresh()
    return VisibleObservation(widgets=tuple(widgets), tree_rows=tuple(tree_rows))


def status(window: QWidget) -> StatusObservation:
    """Read the one visible status bar's message or selectable direct labels."""
    snapshot = LiveWidgetSnapshot()
    bars = [
        bar
        for bar in snapshot.descendants(window, QStatusBar)
        if snapshot.on_screen(bar) and bar.window() is window.window()
    ]
    bar = unique("status bar", bars, [bar.objectName() for bar in bars])
    message = bar.currentMessage()
    if not message:
        labels = snapshot.descendants(
            bar, QLabel, options=Qt.FindChildOption.FindDirectChildrenOnly
        )
        message = "\n".join(
            label.text() for label in labels if snapshot.on_screen(label)
        )
    return StatusObservation(message)


def _shown_dialogs(snapshot: LiveWidgetSnapshot, window: QWidget) -> list[QDialog]:
    return [
        dialog
        for dialog in snapshot.descendants(window, QDialog)
        if snapshot.on_screen(dialog)
    ]


def find_dialog(window: QWidget, title: str) -> QDialog:
    """Find the unique visible descendant dialog with the exact title."""
    shown = _shown_dialogs(LiveWidgetSnapshot(), window)
    return unique(
        title,
        [dialog for dialog in shown if dialog.windowTitle() == title],
        [dialog.windowTitle() for dialog in shown],
    )


def dialogs(window: QWidget) -> tuple[DialogObservation, ...]:
    """List visible descendant dialogs and their visible, nonempty widget text."""
    snapshot = LiveWidgetSnapshot()
    return tuple(
        DialogObservation(
            dialog.windowTitle(),
            tuple(
                text
                for widget in snapshot.descendants(dialog, QWidget)
                if snapshot.on_screen(widget) and (text := display_text(widget))
            ),
            _dialog_frame_within_screen(dialog),
            _dialog_height_fraction(dialog),
        )
        for dialog in _shown_dialogs(snapshot, window)
    )


def legends(window: QWidget) -> LegendObservation:
    """Read visible artist text only from visible matplotlib figure canvases."""
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

    snapshot = LiveWidgetSnapshot()
    texts: list[str] = []
    for canvas in snapshot.descendants(window, FigureCanvasQTAgg):
        if not snapshot.on_screen(canvas):
            continue
        for axes in canvas.figure.axes:
            legend = axes.get_legend()
            if axes.get_visible() and legend is not None and legend.get_visible():
                texts.extend(
                    t.get_text() for t in legend.get_texts() if t.get_visible()
                )
    return LegendObservation(tuple(texts))


def plots(window: QWidget) -> PlotObservation:
    """Read labels, the visible center title and stroked curves from shown axes.

    Hidden axes/canvases, transparent lines, empty paths and paths outside
    the displayed axes do not count. Counts describe public rendered artists,
    not acquisition results; use a PNG to review appearance and occlusion.
    """
    snapshot = LiveWidgetSnapshot()
    observed: list[PlotAxesObservation] = []
    for canvas in snapshot.descendants(window, FigureCanvasQTAgg):
        if not snapshot.on_screen(canvas):
            continue
        for axes in canvas.figure.axes:
            if not axes.get_visible():
                continue
            curves = sum(
                1
                for line in axes.lines
                if line.get_visible()
                and line.get_alpha() != 0
                and line.get_linewidth() > 0
                and line.get_linestyle() not in ("None", "", " ")
                and line.get_path()
                .transformed(line.get_transform())
                .intersects_bbox(axes.bbox, filled=False)
            )
            xmin, xmax = axes.get_xlim()
            ymin, ymax = axes.get_ylim()
            observed.append(
                PlotAxesObservation(
                    axes.get_xlabel()
                    if axes.xaxis.get_visible() and axes.xaxis.label.get_visible()
                    else "",
                    axes.get_ylabel()
                    if axes.yaxis.get_visible() and axes.yaxis.label.get_visible()
                    else "",
                    curves,
                    (float(xmin), float(xmax)),
                    (float(ymin), float(ymax)),
                    tuple(
                        t.get_text()
                        for t in axes.texts
                        if t.get_visible() and t.get_text()
                    ),
                    tuple(im.get_clim() for im in axes.images if im.get_visible()),
                    title=axes.title.get_text() if axes.title.get_visible() else "",
                )
            )
    return PlotObservation(tuple(observed))


def plot_marker_count(widget: QWidget) -> int:
    """Count visible scatter marks inside a shown canvas's only visible axes."""
    if not isinstance(widget, FigureCanvasQTAgg):
        raise TypeError("Expected a Matplotlib canvas")
    if not on_screen(widget):
        raise LookupError("Canvas is not visible")
    visible_axes = [axes for axes in widget.figure.axes if axes.get_visible()]
    axes = unique(
        "visible plot axes", visible_axes, [ax.get_title() for ax in visible_axes]
    )
    return _visible_markers(axes)


def _visible_markers(axes: Axes) -> int:
    count = 0
    left, bottom, right, top = axes.bbox.extents
    for markers in axes.collections:
        if not isinstance(markers, PathCollection) or not markers.get_visible():
            continue
        face = np.asarray(markers.get_facecolor())
        edge = np.asarray(markers.get_edgecolor())
        if not markers.get_paths() or not (face[:, 3].any() or edge[:, 3].any()):
            continue
        centers = np.ma.asarray(markers.get_offsets(), dtype=float).filled(np.nan)
        x, y = markers.get_offset_transform().transform(centers).T
        count += int(
            np.count_nonzero((left <= x) & (x <= right) & (bottom <= y) & (y <= top))
        )
    return count


def plot_point(
    window: QWidget, x: float, y: float, *, object_name: str | None = None
) -> tuple[int, int]:
    """Map visible data coordinates on a single axes, optionally scoped to a canvas."""
    snapshot = LiveWidgetSnapshot()
    candidates = [
        (canvas, axes)
        for canvas in snapshot.descendants(window, FigureCanvasQTAgg)
        if snapshot.on_screen(canvas)
        and (object_name is None or canvas.objectName() == object_name)
        for axes in canvas.figure.axes
        if axes.get_visible()
    ]
    scope = (
        "visible plot axes" if object_name is None else f"visible axes in {object_name}"
    )
    canvas, axes = unique(
        scope, candidates, [axes.get_title() for _, axes in candidates]
    )
    px, py = axes.transData.transform((x, y))
    dpr = canvas.device_pixel_ratio
    point = QPoint(round(px / dpr), round((canvas.figure.bbox.height - py) / dpr))
    if not axes.bbox.contains(px, py) or not canvas.visibleRegion().contains(point):
        raise LookupError(f"Plot point ({x}, {y}) is not visible")
    screen = canvas.mapToGlobal(point)
    return screen.x(), screen.y()


def plot_pointer_at(widget: QWidget, screen: QPoint) -> tuple[float, float]:
    """Read native event data from a real move on a visible, usable canvas."""
    if not isinstance(widget, FigureCanvasQTAgg):
        raise TypeError("Expected a Matplotlib canvas")
    if not can_interact(widget) or not widget.visibleRegion().contains(
        widget.mapFromGlobal(screen)
    ):
        raise LookupError("Pointer target is not usable")
    coordinates: tuple[float, float] | None = None

    def capture(event: MouseEvent) -> None:
        nonlocal coordinates
        if event.xdata is not None and event.ydata is not None:
            coordinates = float(event.xdata), float(event.ydata)

    connection = widget.mpl_connect("motion_notify_event", capture)
    try:
        input.mouse_move(widget, screen)
    finally:
        widget.mpl_disconnect(connection)
    if coordinates is None:
        raise LookupError("Pointer did not land on plot data")
    return coordinates


def plot_inches(widget: QWidget) -> tuple[float, ...]:
    """Read the shown canvas's native Figure size in inches."""
    if not isinstance(widget, FigureCanvasQTAgg):
        raise TypeError("Expected a Matplotlib canvas")
    return tuple(float(value) for value in widget.figure.get_size_inches())


def colour_bounds(widget: QWidget, colour: str) -> tuple[float, float, float, float]:
    """Locate exact painted RGB pixels in widget-local Qt logical coordinates."""
    pixmap = widget.grab()
    image = pixmap.toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    pixels = np.frombuffer(
        image.constBits().asstring(image.sizeInBytes()), dtype=np.uint8
    ).reshape(image.height(), image.width(), 4)
    rows, cols = np.nonzero(
        np.all(pixels[:, :, :3] == QColor(colour).getRgb()[:3], axis=2)
    )
    if not len(cols):
        raise LookupError(f"No pixels of {colour} on {widget.objectName()}")
    dpr = pixmap.devicePixelRatio()
    return (
        cols.min() / dpr,
        rows.min() / dpr,
        (cols.max() - cols.min() + 1) / dpr,
        (rows.max() - rows.min() + 1) / dpr,
    )


def image_center_colour(widget: QWidget) -> str:
    """Read the displayed raster's centre pixel as a hex RGB colour."""
    if not isinstance(widget, QLabel):
        raise TypeError("Expected a raster label")
    pixmap = widget.pixmap()
    if pixmap.isNull():
        raise ValueError("Label has no displayed raster")
    return pixmap.toImage().pixelColor(pixmap.width() // 2, pixmap.height() // 2).name()


def plot_label_bounds(window: QWidget) -> tuple[PlotLabelBoundsObservation, ...]:
    """Read renderer bounds for nonempty visible ylabels on shown canvases.

    Call after a screenshot or Qt paint has rendered the current geometry.
    Coordinates share the canvas renderer's pixel space, not screen pixels.
    """
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

    snapshot = LiveWidgetSnapshot()
    observed: list[PlotLabelBoundsObservation] = []
    for canvas in snapshot.descendants(window, FigureCanvasQTAgg):
        if not snapshot.on_screen(canvas):
            continue
        renderer = canvas.get_renderer()
        for axes in canvas.figure.axes:
            label = axes.yaxis.label
            if (
                axes.get_visible()
                and axes.yaxis.get_visible()
                and label.get_visible()
                and label.get_text()
            ):
                bounds = label.get_window_extent(renderer)
                observed.append(
                    PlotLabelBoundsObservation(
                        canvas.objectName(),
                        float(canvas.figure.bbox.x0),
                        float(axes.bbox.x0),
                        float(bounds.x0),
                        float(bounds.x1),
                        float(canvas.figure.bbox.x1),
                    )
                )
    return tuple(observed)


def tabs(bar: QTabBar) -> TabObservation:
    """Read the visible bar's selected caption and all captions in tab order."""
    return TabObservation(bar.tabText(bar.currentIndex()), tab_captions(bar))


def hover_option(widget: QWidget, value: str, evidence: Path | None) -> str:
    """Hover a visible option by exact caption and return its rendered tooltip.

    The combo must already be open. A closed popup, unavailable or ambiguous
    option or missing tooltip raises LookupError. A non-combo raises TypeError.
    Write a popup-only PNG if given evidence; do not scroll or select the option.
    """
    if not isinstance(widget, QComboBox):
        raise TypeError("hover_option requires QComboBox")
    view = widget.view()
    viewport = view.viewport() if view is not None else None
    model = widget.model()
    if view is None or viewport is None or model is None or not can_interact(viewport):
        raise LookupError("Combo has no interactable option popup")
    visible = viewport.visibleRegion()
    candidates = []
    for row in range(widget.count()):
        if widget.itemText(row) != value:
            continue
        index = model.index(row, widget.modelColumn(), widget.rootModelIndex())
        rect = view.visualRect(index)
        if not rect.isEmpty() and visible.contains(rect.center()):
            candidates.append((index, rect.center()))
    index, point = unique(value, candidates, [str(i.row()) for i, _ in candidates])
    expected = index.data(Qt.ItemDataRole.ToolTipRole)
    if not isinstance(expected, str):
        raise LookupError(f"{value!r} has no tooltip")
    return hover_tooltip(viewport, point, expected, value, evidence)


def hover_tooltip(
    widget: QWidget, point: QPoint, expected: str, target: str, evidence: Path | None
) -> str:
    """Hover widget-local point and read the tooltip rendered by Qt.

    expected distinguishes this popup from a still-visible previous one. The
    return value and optional evidence PNG come only from the visible popup.
    target labels watchdog failures. Empty expected raises LookupError.
    """
    if not expected:
        raise LookupError(f"{target!r} has no tooltip")
    input.mouse_hover(widget, point)
    qt_until(
        lambda: QToolTip.isVisible() and QToolTip.text() == expected,
        label=f"tooltip after hovering {target!r}",
    )
    shown = visible_tooltip(evidence=evidence)
    assert shown is not None
    return shown


def visible_tooltip(*, evidence: Path | None = None) -> str | None:
    """Read only the visible Qt tooltip as rendered plain text, or None.

    Write an optional PNG of that popup without pumping further input or timers.
    Raise OSError if Qt cannot save it.
    """
    if not QToolTip.isVisible():
        return None
    if evidence is not None:
        popup = unique(
            "tooltip popup",
            [
                w
                for w in QApplication.topLevelWidgets()
                if w.windowType() == Qt.WindowType.ToolTip and w.isVisible()
            ],
            [],
        )
        evidence.parent.mkdir(parents=True, exist_ok=True)
        if not popup.grab().save(str(evidence), "PNG"):
            raise OSError(f"Could not save tooltip screenshot: {evidence}")
    # Use Qt's rich-text rendering rules on the actual popup's content.
    reader = QTextEdit()
    reader.setText(QToolTip.text())
    return reader.toPlainText()


def screenshot(window: QWidget, path: Path) -> Path:
    """Grab the window to caller-chosen PNG path, creating parent directories.

    Visible dialogs are grabbed separately beside it as ``<stem>-dialog-N.png``
    because top-level dialog windows are not included in QWidget.grab().
    Owned top-level main windows and floating docks use ``<stem>-window-N.png``.
    The active visible popup belonging to this window is saved separately as
    ``<stem>-popup.png``. Other windows' popups are never captured.
    Raises OSError if Qt cannot save any image.
    """
    QApplication.processEvents()
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot = LiveWidgetSnapshot()
    widgets = [
        *([window] if snapshot.contains(window) else []),
        *snapshot.descendants(window, QDialog),
    ]
    visible_index = 0
    for widget in widgets:
        if not (snapshot.contains(widget) and widget.isVisible()):
            continue
        output = (
            path
            if visible_index == 0
            else path.with_stem(f"{path.stem}-dialog-{visible_index}")
        )
        visible_index += 1
        if not widget.grab().save(str(output), "PNG"):
            raise OSError(f"Could not save screenshot: {output}")
        snapshot.refresh()
    owned_windows = (
        child
        for child in snapshot.descendants(window, QWidget)
        if isinstance(child, (QMainWindow, QDockWidget))
    )
    for index, owned_window in enumerate(owned_windows, 1):
        if (
            snapshot.contains(owned_window)
            and owned_window.isVisible()
            and owned_window.isWindow()
        ):
            output = path.with_stem(f"{path.stem}-window-{index}")
            if not owned_window.grab().save(str(output), "PNG"):
                raise OSError(f"Could not save screenshot: {output}")
            snapshot.refresh()
    popup = QApplication.activePopupWidget()
    if popup is not None and snapshot.contains(popup) and popup.isVisible():
        # isAncestorOf excludes child windows, so follow Qt's public parent chain.
        parent = popup.parentWidget()
        while parent is not None and parent is not window:
            parent = parent.parentWidget()
        if parent is window:
            output = path.with_stem(f"{path.stem}-popup")
            if not popup.grab().save(str(output), "PNG"):
                raise OSError(f"Could not save screenshot: {output}")
    return path


def _dialog_frame_within_screen(dialog: QDialog) -> bool:
    screen = dialog.screen()
    if screen is None:
        raise RuntimeError("Visible dialog has no screen")
    return screen.availableGeometry().contains(dialog.frameGeometry())


def _dialog_height_fraction(dialog: QDialog) -> float:
    screen = dialog.screen()
    if screen is None:
        raise RuntimeError("Visible dialog has no screen")
    return dialog.height() / screen.availableGeometry().height()
