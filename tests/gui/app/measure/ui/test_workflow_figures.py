"""The figure page a workflow shares with the operations it runs."""

from collections.abc import Iterator

import pytest
from matplotlib.figure import Figure
from qtpy.QtWidgets import QApplication, QVBoxLayout, QWidget
from zcu_tools.experiment.workflows import WorkflowPlots
from zcu_tools.gui.app.measure.ui.workflow_figures import WorkflowFigures
from zcu_tools.gui.session.adapters.qt_owner_scheduler import QtOwnerScheduler
from zcu_tools.plotting.plots import Plots

from tests.gui._user_input import ComponentDriver


@pytest.fixture
def page(qapp: QApplication) -> Iterator[tuple[ComponentDriver, WorkflowPlots]]:
    window = QWidget()
    owner = QtOwnerScheduler()
    view = WorkflowFigures(owner, lambda: plots, window)
    plots = WorkflowPlots(view)
    QVBoxLayout(window).addWidget(view)
    window.resize(500, 400)
    window.show()
    yield ComponentDriver(window), plots
    plots.finish()
    plots.release()
    view.dispose()
    window.close()
    window.deleteLater()
    owner.deleteLater()
    qapp.processEvents()


def _add(plots: Plots, name: str) -> None:
    """Show a figure that its y label identifies on screen."""
    figure, axes = plots.subplots(num=name)
    axes.set_ylabel(name)
    figure.show()
    QApplication.processEvents()


def _update(plots: Plots, name: str) -> None:
    """Publish new data on a figure already shown."""

    @plots.on_plot_thread
    def update(title: str) -> tuple[Figure]:
        plots[name].axes[0].set_title(title)
        return (plots[name],)

    update("updated")
    QApplication.processEvents()


def _shown(ui: ComponentDriver) -> list[str]:
    return [axes.ylabel for axes in ui.plots().axes]


def test_the_page_follows_the_latest_figure_until_a_tile_is_clicked(page) -> None:
    ui, plots = page
    _add(plots, "trend")
    first = plots.start_operation()
    for name in ("a", "b", "c", "d"):
        _add(first, name)
    assert (_shown(ui), ui.observe("2 / 2").visible) == (["d"], True)
    _update(plots, "trend")
    assert _shown(ui) == ["trend", "a", "b", "c"]

    assert ui.observe("Follow latest").checked
    ui.click(object_name="figures.tile.workflow.1")
    assert not ui.observe("Follow latest").checked
    _add(plots, "late")
    _update(first, "d")
    assert _shown(ui) == ["trend", "a", "b", "c"]
    ui.click("Next page")
    assert _shown(ui) == ["d", "late"]
    ui.click("Follow latest")
    _update(plots, "trend")
    assert _shown(ui) == ["trend", "a", "b", "c"]
    first.finish()
    QApplication.processEvents()
    assert _shown(ui) == ["trend", "a", "b", "c"], "The last redraw is not new data"

    second = plots.start_operation()
    _add(second, "a")
    assert _shown(ui) == ["trend", "late", "a"], "A new operation replaces the old set"
    assert not ui.observe(object_name="figures.pager.workflow").visible
    second.finish()
