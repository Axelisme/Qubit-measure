"""Visible results navigation captions shared by browser interaction scenarios."""

from qtpy.QtCore import QRect
from qtpy.QtWidgets import QWidget

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver, menus


def wait_for_results(ui: ComponentDriver) -> None:
    """Wait for the visible index to be complete before an unrelated UI scenario."""

    def ready() -> bool:
        status = ui.observe(object_name="results.index_status")
        return status.visible and status.text.startswith("Index ready:")

    qt_until(ready, label="Results browser index ready")


def navigation_path(ui: ComponentDriver, path: tuple[str, ...]) -> tuple[str, ...]:
    """Resolve semantic captions to their currently visible decorated path."""
    matches = [
        row.path
        for row in ui.visible().tree_rows
        if tuple(part.split("  (", 1)[0] for part in row.path) == path
    ]
    if len(matches) != 1:
        raise LookupError(f"{path!r}: {len(matches)} visible paths")
    return matches[0]


def figures(ui: ComponentDriver) -> list[tuple[str, str]]:
    """Read the (caption, tooltip) of each gallery card that is on screen."""
    rows = ui.table_rows(object_name="results.gallery")
    return [(row.columns[0], row.tooltips[0]) for row in rows]


def click_figure(ui: ComponentDriver, number: int) -> None:
    """Click a gallery card that is fully on screen."""
    ui.click_table_cell(number, 0, object_name="results.gallery")


def _card(ui: ComponentDriver, number: int) -> tuple[QWidget, QRect]:
    view = ui.item_view("results.gallery")
    model, viewport = view.model(), view.viewport()
    assert model is not None and viewport is not None
    return viewport, view.visualRect(model.index(number, 0))


def figure_action(ui: ComponentDriver, number: int, action: str) -> None:
    """Choose action from the context menu of a gallery card on screen."""
    viewport, card = _card(ui, number)
    menus.invoke_context_action(viewport, card.center(), action, None)


def figure_size(ui: ComponentDriver, number: int) -> tuple[int, int]:
    """Read a gallery card's width and height in logical pixels."""
    _, card = _card(ui, number)
    return card.width(), card.height()


def figure_colour(ui: ComponentDriver, number: int) -> str:
    """Read the painted colour in the middle of a gallery card's picture."""
    viewport, card = _card(ui, number)
    painted = viewport.grab(card).toImage()
    return painted.pixelColor(card.width() // 2, card.height() * 3 // 5).name()
