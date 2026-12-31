"""Read and click the Results browser as a user sees it."""

from qtpy.QtCore import QRect
from qtpy.QtGui import QClipboard
from qtpy.QtWidgets import QApplication, QWidget

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver, menus

GALLERY = "results.gallery"


def wait_for_results(ui: ComponentDriver) -> None:
    """Wait for the visible index to be complete before an unrelated UI scenario."""

    def ready() -> bool:
        status = ui.observe(object_name="results.index_status")
        return status.visible and status.text.startswith("Index ready:")

    qt_until(ready, label="Results browser index ready")


def navigation(ui: ComponentDriver) -> dict[tuple[str, ...], tuple[str, ...]]:
    """Map each visible navigation path, without run counts, to its exact captions."""
    return {
        tuple(part.split("  (", 1)[0] for part in row.path): row.path
        for row in ui.visible().tree_rows
        if row.tree_name == "results.navigation"
    }


def navigation_path(ui: ComponentDriver, path: tuple[str, ...]) -> tuple[str, ...]:
    """Return the exact captions of one visible navigation path."""
    return navigation(ui)[path]


def figures(ui: ComponentDriver) -> list[tuple[str, str]]:
    """Read the (caption, tooltip) of each gallery card that is on screen."""
    QApplication.processEvents()
    rows = ui.table_rows(object_name=GALLERY)
    return [(row.columns[0], row.tooltips[0]) for row in rows]


def click_figure(ui: ComponentDriver, number: int) -> None:
    """Click a gallery card that is fully on screen."""
    ui.click_table_cell(number, 0, object_name=GALLERY)


def cards(ui: ComponentDriver) -> tuple[QWidget, list[QRect]]:
    """Return the gallery's drawing area and every card's place in it."""
    QApplication.processEvents()  # The list lays its cards out one event later.
    view = ui.item_view(GALLERY)
    model, viewport = view.model(), view.viewport()
    assert model is not None and viewport is not None
    rows = range(model.rowCount())
    return viewport, [view.visualRect(model.index(row, 0)) for row in rows]


def figure_action(ui: ComponentDriver, number: int, action: str) -> None:
    """Choose action from the context menu of a gallery card on screen."""
    viewport, places = cards(ui)
    menus.invoke_context_action(viewport, places[number].center(), action, None)


def picture(ui: ComponentDriver, number: int) -> tuple[str, float]:
    """Read a gallery picture's middle colour and its painted width / height."""
    viewport, places = cards(ui)
    card = places[number]
    shot = viewport.grab(card).toImage()
    x, y = card.width() // 2, card.height() * 3 // 5
    colour = shot.pixelColor(x, y)
    across = sum(shot.pixelColor(i, y) == colour for i in range(card.width()))
    down = sum(shot.pixelColor(x, i) == colour for i in range(card.height()))
    return colour.name(), across / down


def clipboard() -> QClipboard:
    """Return the clipboard the copy commands write to."""
    found = QApplication.clipboard()
    assert found is not None
    return found
