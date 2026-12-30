"""The figure panes a user pages, selects, resizes and captures."""

from __future__ import annotations

from collections.abc import Iterator
from io import BytesIO
from operator import attrgetter
from threading import Event
from typing import Literal

import pytest
from matplotlib.artist import Artist
from matplotlib.figure import Figure
from PIL import Image
from zcu_tools.gui.app.measure.adapter import (
    AdapterCapabilities,
    Analysis,
    AnalysisMode,
    PostAnalysis,
)
from zcu_tools.gui.app.measure.figure_export import render_figure_reading_png
from zcu_tools.gui.app.measure.ui.experiment_figure_area import ExperimentFigureArea
from zcu_tools.gui.app.measure.ui.figure_tile import FigureTileCanvas
from zcu_tools.plotting.figures import FigureCollection
from zcu_tools.plotting.plots import Plots

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._app_launch import LaunchedMeasureApp
from tests.gui.app.measure._native_save_support import PaneSummary
from tests.gui.app.measure._offline_app import draw, experiment, offline_app, press

COLOURS = ("#c02020", "#208020", "#2020c0", "#a020a0", "#208080", "#a06020")


def _coloured(plots: Plots, stage: str, count: int) -> PaneSummary:
    """Draw count figures told apart by their legend and their background."""
    for index in range(count):
        name = f"{stage} {index + 1}"
        draw(plots, name)
        plots[name].set_facecolor(COLOURS[index])
    return PaneSummary()


def _names(stage: str, *indexes: int) -> tuple[str, ...]:
    return tuple(f"{stage} {index}" for index in indexes)


def _captured(app: LaunchedMeasureApp, tab_id: str, stage: str) -> int:
    """Return which figure of the stage a capture shows, counted from one."""
    png = app.window.take_figure_screenshot_for_subtab(tab_id, stage)
    with Image.open(BytesIO(png)) as image:
        corner = image.convert("RGB").tobytes()[:3]
    return COLOURS.index(f"#{corner.hex()}") + 1


def test_each_stage_pages_its_own_figures_and_captures_the_selected_one(
    qapp, tmp_path
) -> None:
    adapter = experiment(
        run_figures=lambda plots: _coloured(plots, "run", 5),
        analysis=Analysis(
            fn=lambda req, *, plots: _coloured(plots, "fit", 6),
            options=None,
            writeback=None,
        ),
        post_analysis=PostAnalysis(
            fn=lambda req, *, plots: _coloured(plots, "post", 2),
            options=None,
            writeback=None,
        ),
    )
    with offline_app(qapp, tmp_path, adapter) as (app, flow, tab_id):
        press(flow, "Run")
        assert flow.legends().texts == _names("run", 1, 2, 3, 4)
        flow.click("Next page")
        assert flow.legends().texts == _names("run", 5)
        assert _captured(app, tab_id, "run") == 5

        flow.select_tab("Analysis")
        assert flow.legends().texts == ()
        press(flow, "Analyze")
        assert flow.legends().texts == _names("fit", 1, 2, 3, 4)
        assert flow.observe("1 / 2").visible
        assert not flow.observe("Previous page").enabled
        assert _captured(app, tab_id, "analysis") == 1
        tiles = [f"figures.tile.analysis.{index}" for index in range(4)]
        placed = [flow.observe(object_name=tile).bounds for tile in tiles]
        first, second, third, fourth = (bounds for bounds in placed if bounds)
        assert first[0] == third[0] < second[0] == fourth[0]
        assert first[1] == second[1] < third[1] == fourth[1]
        flow.click(object_name=tiles[3])
        assert _captured(app, tab_id, "analysis") == 4
        assert [flow.observe(object_name=tile).bounds for tile in tiles] == placed
        flow.click("Next page")
        assert flow.legends().texts == _names("fit", 5, 6)
        assert flow.observe("2 / 2").visible
        assert not flow.observe("Next page").enabled
        assert _captured(app, tab_id, "analysis") == 5
        flow.click("Previous page")
        assert _captured(app, tab_id, "analysis") == 1

        flow.select_tab("Post-Analysis")
        press(flow, "Run Post-Analysis")
        assert flow.legends().texts == _names("post", 1, 2)
        flow.click(object_name="figures.tile.post_analysis.1")
        assert _captured(app, tab_id, "post_analysis") == 2

        flow.select_tab("Guide")
        assert flow.legends().texts == ()
        flow.select_tab("Run")
        assert flow.legends().texts == _names("run", 5)


def test_a_figure_added_during_the_run_keeps_the_selected_one_and_its_page(
    qapp, tmp_path
) -> None:
    add, finish = Event(), Event()

    def figures(plots: Plots) -> None:
        _coloured(plots, "run", 6)
        assert add.wait(20)
        draw(plots, "late")
        assert finish.wait(20)

    with offline_app(qapp, tmp_path, experiment(run_figures=figures)) as (
        app,
        flow,
        tab_id,
    ):
        flow.click("Run")
        try:
            qt_until(
                lambda: any(w.text == "1 / 2" for w in flow.visible().widgets),
                label="six figures",
            )
            flow.click("Next page")
            flow.click(object_name="figures.tile.run.5")
            add.set()
            qt_until(lambda: "late" in flow.legends().texts, label="seventh figure")
            assert flow.legends().texts == (*_names("run", 5, 6), "late")
            assert flow.observe("2 / 2").visible
            assert _captured(app, tab_id, "run") == 6
        finally:
            add.set()
            finish.set()


def _named(count: int) -> FigureCollection:
    """Build count blank figures, which draw faster than plots."""
    figures = FigureCollection()
    for index in range(1, count + 1):
        figures.adopt(str(index), Figure())
    figures.seal()
    return figures


@pytest.fixture
def area(qapp) -> Iterator[ExperimentFigureArea]:
    widget = ExperimentFigureArea(
        "area",
        AdapterCapabilities(analysis=AnalysisMode.FIT, post_analysis=True),
        schematic=None,
    )
    widget.resize(900, 700)
    widget.show()
    yield widget
    widget.clear_all_figures()
    widget.close()
    widget.deleteLater()


@pytest.mark.parametrize("stage", ["run", "analysis", "post_analysis"])
def test_only_another_collection_returns_to_the_first_figure(
    area: ExperimentFigureArea, stage: Literal["run", "analysis", "post_analysis"]
) -> None:
    flow = ComponentDriver(area)
    pager = f"figures.pager.{stage}"
    shown = _named(6)
    area.show_figures(stage, shown)
    area.select_pane(stage)
    flow.click("Next page")
    flow.click(object_name=f"figures.tile.{stage}.5")

    area.show_figures(stage, shown)
    assert flow.observe("2 / 2").visible
    assert area.get_current_figure_for_pane(stage) is shown["6"]

    replaced = _named(5)
    area.show_figures(stage, replaced)
    assert flow.observe("1 / 2").visible
    assert area.get_current_figure_for_pane(stage) is replaced["1"]

    area.show_figures(stage, _named(4))
    assert not flow.observe(object_name=pager).visible
    area.show_figures(stage, None)
    assert area.get_current_figure_for_pane(stage) is None
    assert flow.observe("(no plot yet)").visible


PAPER, AXES, LABEL = "#edf6ff", "#faf5df", "#b3264b"


def _labelled_figure() -> Figure:
    """Draw a tight layout whose title and axis labels sit on solid colour boxes."""
    figure = Figure(facecolor=PAPER, layout="tight")
    axes = figure.subplots()
    axes.set_facecolor(AXES)
    axes.set(xlim=(0, 4), ylim=(7000, 7008))
    solid = {"facecolor": LABEL, "edgecolor": LABEL}
    axes.set_title("Synthetic signal", bbox=solid, color=LABEL)
    axes.set_xlabel("Time (μs)", bbox=solid, color=LABEL)
    axes.set_ylabel("Amplitude (a.u.)", bbox=solid, color=LABEL)
    return figure


def _parts(flow: ComponentDriver, tile: str) -> dict[str, tuple[float, ...]]:
    """Return the painted axes and label extents as fractions of the painted figure."""
    left, top, width, height = flow.colour_bounds(PAPER, object_name=tile)
    parts = {}
    for name, colour in (("axes", AXES), ("labels", LABEL)):
        x, y, w, h = flow.colour_bounds(colour, object_name=tile)
        parts[name] = (
            (x - left) / width,
            (y - top) / height,
            w / width,
            h / height,
        )
    return parts


def test_a_tile_scales_the_whole_figure_and_maps_the_pointer_back(qapp) -> None:
    canvas = FigureTileCanvas(_labelled_figure())
    canvas.setObjectName("tile")
    canvas.show()
    flow = ComponentDriver(canvas)
    seen = []
    try:
        for width, height in ((420, 900), (1300, 360), (640, 480)):
            flow.resize_window(width, height)
            assert flow.plot_inches(object_name="tile") == (12, 9)
            left, top, w, h = flow.colour_bounds(PAPER, object_name="tile")
            assert w / h == pytest.approx(4 / 3, abs=0.012)
            assert left == pytest.approx(width - left - w, abs=2)
            assert top == pytest.approx(height - top - h, abs=2)
            assert min(left, top) <= 1
            seen.append(_parts(flow, "tile"))

            x, y, w, h = flow.colour_bounds(AXES, object_name="tile")
            bounds = flow.observe(object_name="tile").bounds
            assert bounds is not None
            point = round(bounds[0] + x + w / 4), round(bounds[1] + y + h / 4)
            assert flow.plot_pointer_at(point, object_name="tile") == pytest.approx(
                (1, 7006), abs=0.05
            )
        for part in ("axes", "labels"):
            for other in seen[1:]:
                assert other[part] == pytest.approx(seen[0][part], abs=0.006)
    finally:
        canvas.close()
        canvas.deleteLater()


def test_labels_stay_inside_after_resizing_paging_and_every_export(
    area: ExperimentFigureArea,
) -> None:
    figures = FigureCollection()
    for index in range(1, 6):
        figures.adopt(f"tone {index}", _labelled_figure())
    figures.seal()
    flow = ComponentDriver(area)
    area.show_figures("run", figures)
    tile = "figures.tile.run.0"
    first = _parts(flow, tile)
    x, y, width, height = first["labels"]
    assert x > 0 and y > 0 and x + width < 1 and y + height < 1
    assert first["axes"][0] > x and first["axes"][1] > y

    def unchanged(name: str = tile) -> bool:
        now = _parts(flow, name)
        return all(now[k] == pytest.approx(first[k], abs=0.012) for k in first)

    flow.resize_window(1300, 500)
    assert unchanged()
    flow.click("Next page")
    assert unchanged("figures.tile.run.4")
    flow.click("Previous page")
    render_figure_reading_png(figures["tone 1"])
    assert unchanged()
    area.select_pane("data")
    flow.click(object_name="dataFigureView/run/tone 1")
    area.select_pane("run")
    figures["tone 1"].canvas.draw()
    assert unchanged()


def test_a_failed_export_restores_the_margins_and_axes_positions(qapp) -> None:
    figure = Figure(layout="tight")
    canvas = FigureTileCanvas(figure)
    margins = attrgetter("left", "right", "bottom", "top", "wspace", "hspace")
    try:
        axes = figure.subplots()
        axes.set_box_aspect(0.65)
        axes.set(title="Synthetic signal", xlabel="Time", ylabel="Amplitude")
        canvas.draw()

        def layout() -> tuple[object, ...]:
            return (
                margins(figure.subplotpars),
                axes.get_position(original=True).bounds,
                axes.get_position().bounds,
            )

        before = layout()

        class BrokenSink(BytesIO):
            def write(self, buffer, /) -> int:
                # Bytes arrive only after the export has laid the figure out again.
                assert layout() != before
                raise OSError("export sink rejected PNG")

        with BrokenSink() as sink, pytest.raises(OSError, match="sink rejected PNG"):
            figure.savefig(sink, format="png", dpi=80)
        assert layout() == before
    finally:
        canvas.close()
        canvas.deleteLater()


class _Breakable(Artist):
    """Draw nothing until broken is set, then fail."""

    def __init__(self, broken: Event) -> None:
        super().__init__()
        self._broken = broken

    def draw(self, renderer) -> None:
        if self._broken.is_set():
            raise RuntimeError("synthetic final draw failed")


def test_a_pane_can_be_cleared_after_its_draw_failed(
    area: ExperimentFigureArea,
) -> None:
    broken = Event()
    broken.set()
    figures = _named(1)
    figures["1"].add_artist(_Breakable(broken))
    with pytest.raises(RuntimeError, match="synthetic final draw failed"):
        area.show_figures("run", figures)
    area.show_figures("run", None)
    assert area.get_current_figure_for_pane("run") is None
    assert ComponentDriver(area).observe("(no plot yet)").visible


def test_a_failed_final_draw_clears_the_preview_and_keeps_the_data_usable(
    qapp, tmp_path
) -> None:
    broken, finish = Event(), Event()

    def figures(plots: Plots) -> None:
        draw(plots, "live")
        assert finish.wait(20)
        plots["live"].add_artist(_Breakable(broken))
        broken.set()

    def analyze(req, *, plots: Plots) -> PaneSummary:
        draw(plots, "fit")
        return PaneSummary()

    adapter = experiment(
        run_figures=figures,
        analysis=Analysis(fn=analyze, options=None, writeback=None),
    )
    with offline_app(qapp, tmp_path, adapter) as (_, flow, _):
        flow.click("Run")
        try:
            qt_until(lambda: flow.legends().texts == ("live",), label="live figure")
            flow.select_tab("Data")
        finally:
            finish.set()
        qt_until(lambda: bool(flow.dialogs()), label="failure notice")
        (notice,) = flow.dialogs()
        assert notice.title == "Run failed"
        assert (
            "Measurement data was retained in this tab. Save it to keep it on disk. "
            "Cause: synthetic final draw failed" in "\n".join(notice.texts)
        )
        flow.dialog("Run failed").click("OK")
        assert flow.tabs("Data").current == "Data"
        assert flow.observe(object_name="previewEmpty_run").visible
        flow.select_tab("Run")
        assert flow.legends().texts == ()

        flow.select_tab("Analysis")
        press(flow, "Analyze")
        assert flow.legends().texts == ("fit",)
        flow.select_tab("Data")
        flow.click("Save All")
        assert flow.status().text.startswith("Saved ")


@pytest.mark.parametrize("analysed", [False, True], ids=["run-only", "analysis"])
def test_unsupported_stages_have_no_tab_and_no_preview(
    qapp, tmp_path, *, analysed: bool
) -> None:
    analysis = Analysis(
        fn=lambda req, *, plots: PaneSummary(), options=None, writeback=None
    )
    adapter = experiment(analysis=analysis if analysed else None)
    with offline_app(qapp, tmp_path, adapter) as (_, flow, _):
        middle = ("Analysis",) if analysed else ()
        assert flow.tabs("Run").captions == ("Run", *middle, "Data", "Guide")
        press(flow, "Run")
        flow.select_tab("Data")
        cards = [
            widget.text
            for widget in flow.visible().widgets
            if widget.object_name.startswith("previewTitle_")
        ]
        assert cards == ["Run", *middle]
