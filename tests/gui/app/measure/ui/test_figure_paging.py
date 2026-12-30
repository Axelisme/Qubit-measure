"""Named pane paging through visible controls and the public Figure reader."""

from typing import Literal

import pytest
from matplotlib.figure import Figure
from qtpy.QtWidgets import QApplication
from zcu_tools.gui.app.measure.adapter import AdapterCapabilities, AnalysisMode
from zcu_tools.gui.app.measure.ui.experiment_figure_area import ExperimentFigureArea
from zcu_tools.plotting.figures import FigureCollection

from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure.artifacts._snapshots import ready_figures
from tests.gui.app.measure.ui._preview_gallery_support import fake_renderer


def figures(count: int) -> FigureCollection:
    """Build synthetic named, saveable Figures without a lab dependency."""
    collection = FigureCollection()
    for index in range(1, count + 1):
        figure = Figure()
        axes = figure.subplots()
        axes.plot([0, 1, 2], [0, index, 0], label=f"Tone {index}")
        axes.set_xlabel("Time")
        axes.legend()
        collection.adopt(f"Tone {index}", figure)
    collection.seal()
    return collection


@pytest.fixture
def area(qapp):
    widget = ExperimentFigureArea(
        "paging",
        AdapterCapabilities(analysis=AnalysisMode.FIT, post_analysis=True),
        preview_renderer=fake_renderer,
        schematic=None,
    )
    widget.resize(1100, 760)
    widget.show()
    yield widget
    widget.clear_all_figures()
    widget.close()
    widget.deleteLater()


def present(
    area: ExperimentFigureArea,
    pane: Literal["run", "analysis", "post_analysis"],
    collection: FigureCollection,
) -> None:
    """Bootstrap named canvases through the public attachment and presentation seams."""
    area.show_figures(pane, collection)
    area.select_pane(pane)
    QApplication.processEvents()


@pytest.mark.parametrize("pane", ["run", "analysis", "post_analysis"])
@pytest.mark.parametrize("count", [5, 6])
def test_paging_selection_identity_and_clear(
    area, pane: Literal["run", "analysis", "post_analysis"], count: int
):
    flow = ComponentDriver(area)
    pager = f"figures.pager.{pane}"
    present(area, pane, figures(3))
    assert flow.legends().texts == ("Tone 1", "Tone 2", "Tone 3")
    assert not any(w.object_name == pager for w in flow.visible().widgets)

    collection = figures(count)
    present(area, pane, collection)
    assert flow.legends().texts == tuple(f"Tone {i}" for i in range(1, 5))
    assert flow.observe("1 / 2").visible
    assert not flow.observe("Previous page").enabled
    assert area.get_current_figure_for_pane(pane) is collection["Tone 1"]
    flow.click("Next page")
    assert flow.legends().texts == tuple(f"Tone {i}" for i in range(5, count + 1))
    assert flow.observe("2 / 2").visible
    assert not flow.observe("Next page").enabled
    assert area.get_current_figure_for_pane(pane) is collection["Tone 5"]
    # Canvas object names are public interaction targets, not private state.
    flow.click(object_name=f"figures.tile.{pane}.{count - 1}")
    assert area.get_current_figure_for_pane(pane) is collection[f"Tone {count}"]
    present(area, pane, collection)
    assert flow.observe("2 / 2").visible
    assert area.get_current_figure_for_pane(pane) is collection[f"Tone {count}"]
    flow.click("Previous page")
    assert area.get_current_figure_for_pane(pane) is collection["Tone 1"]
    assert flow.observe("1 / 2").visible
    area.clear_all_figures()
    assert not flow.observe(object_name=pager).visible
    assert area.get_current_figure_for_pane(pane) is None


@pytest.mark.parametrize("pane", ["run", "analysis", "post_analysis"])
def test_tiled_heatmap_ylabels_fit_after_resize_and_paging(
    area, pane: Literal["run", "analysis", "post_analysis"]
):
    def heatmap_figure(index: int) -> Figure:
        figure = Figure()
        heatmap, line = figure.subplots(ncols=2)
        heatmap.pcolormesh([0, 1, 2], [7000, 7001, 7002], [[1, 2], [3, 4]])
        heatmap.set_xlabel("DC value (A)")
        heatmap.set_ylabel("Frequency (MHz)")
        line.plot([7000, 7001, 7002], [0, index, 0], label=f"Tone {index}")
        line.set_xlabel("Frequency (MHz)")
        line.legend()
        return figure

    collection = FigureCollection()
    for index in range(1, 6):
        collection.adopt(f"Tone {index}", heatmap_figure(index))
    collection.seal()
    flow = ComponentDriver(area)
    # Showing a single figure keeps its native axes.
    single = heatmap_figure(1)
    original_positions = tuple(ax.get_position().bounds for ax in single.axes)
    area.show_figures("run", ready_figures(single))
    assert all(
        b.canvas_left <= b.ylabel_left <= b.axes_left for b in flow.plot_label_bounds()
    )
    assert tuple(ax.get_position().bounds for ax in single.axes) == original_positions

    present(area, pane, collection)
    bounds = flow.plot_label_bounds()
    assert len(bounds) == 4
    assert all(b.canvas_left <= b.ylabel_left <= b.axes_left for b in bounds), bounds
    assert all(b.ylabel_right <= b.canvas_right for b in bounds), bounds
    flow.click("Next page")
    bounds = flow.plot_label_bounds()
    assert len(bounds) == 1
    assert bounds[0].canvas_name == f"figures.tile.{pane}.4"
    assert bounds[0].canvas_left <= bounds[0].ylabel_left <= bounds[0].axes_left
    flow.click("Previous page")
    assert all(
        b.canvas_left <= b.ylabel_left <= b.axes_left for b in flow.plot_label_bounds()
    )


def test_data_named_previews_page_and_reset(area):
    flow = ComponentDriver(area)
    present(area, "run", figures(3))
    area.select_pane("data")
    QApplication.processEvents()
    assert not any(
        w.object_name == "figures.pager.data.run" for w in flow.visible().widgets
    )
    assert {"Tone 1", "Tone 2", "Tone 3"} <= {w.text for w in flow.visible().widgets}
    collection = figures(5)
    present(area, "run", collection)
    area.select_pane("data")
    QApplication.processEvents()
    assert {f"Tone {i}" for i in range(1, 5)} <= {
        w.text for w in flow.visible().widgets
    }
    assert flow.observe("1 / 2").visible
    flow.click("Next page")
    assert flow.observe("2 / 2").visible
    assert flow.observe("Tone 5").visible
    area.select_pane("run")
    area.select_pane("data")
    QApplication.processEvents()
    assert flow.observe("2 / 2").visible
    area.clear_all_figures()
    assert not flow.observe(object_name="figures.pager.data.run").visible
