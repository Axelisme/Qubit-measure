"""The Data page's figure previews and the reading view they open."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from io import BytesIO
from threading import Event

import pytest
from matplotlib import rc_context
from matplotlib.artist import Artist
from matplotlib.figure import Figure
from PIL import Image
from qtpy.QtCore import QRect, Qt
from zcu_tools.gui.app.measure.adapter import (
    AdapterCapabilities,
    Analysis,
    AnalysisMode,
    PostAnalysis,
)
from zcu_tools.gui.app.measure.figure_export import DATA_READING_DPI, SAVE_DPI
from zcu_tools.gui.app.measure.ui.data_figure_preview_gallery import (
    DataFigurePreviewGallery,
)
from zcu_tools.gui.app.measure.ui.experiment_figure_area import ExperimentFigureArea
from zcu_tools.gui.app.measure.ui.run_load_dialog import RunLoadDialog
from zcu_tools.plotting.figures import FigureCollection
from zcu_tools.plotting.plots import Plots

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._native_save_support import PaneSummary
from tests.gui.app.measure._offline_app import draw, experiment, offline_app, press
from tests.gui.app.measure.ui._qt_interactions import modal_action

GALLERY, READING = "dataFigurePreviewGallery", "dataFigureReadingImage"
STAGES = ("run", "analysis", "post_analysis")
CARDS = {"run": "run", "analysis": "analysis", "post_analysis": "post"}
COLOURS = {
    "run": ("#c02020", "#208020"),
    "analysis": ("#2020c0", "#a020a0"),
    "post_analysis": ("#208080", "#a06020"),
}
LONG_NAME = "averaged_readout_demodulation_window_calibration_reference_quadrature_with_background_and_drift"


def _collection(figures: dict[str, Figure]) -> FigureCollection:
    collection = FigureCollection()
    for name, figure in figures.items():
        collection.adopt(name, figure)
    collection.seal()
    return collection


def _solid_png(figure: Figure) -> bytes:
    """Stand in for the preview renderer with one colour, or fail for "broken"."""
    colour = str(figure.get_label())
    if colour == "broken":
        raise ValueError("synthetic preview failure")
    output = BytesIO()
    Image.new("RGB", (640, 480), colour).save(output, format="PNG")
    return output.getvalue()


@pytest.fixture
def make_gallery(qapp) -> Iterator[Callable[..., ComponentDriver]]:
    """Show solid-colour previews of the given stages in a 1000 px wide gallery."""
    opened: list[DataFigurePreviewGallery] = []

    def make(**stages: dict[str, str]) -> ComponentDriver:
        gallery = DataFigurePreviewGallery(
            AdapterCapabilities(
                analysis=AnalysisMode.FIT if len(stages) > 1 else AnalysisMode.NONE,
                post_analysis=len(stages) > 2,
            ),
            renderer=_solid_png,
            read_png=lambda stage, name: _solid_png(Figure(label="#808080")),
        )
        opened.append(gallery)
        gallery.show_figures(
            {
                stage: _collection(
                    {name: Figure(label=colour) for name, colour in figures.items()}
                )
                for stage, figures in stages.items()
            }
        )
        gallery.resize(1000, 1000)
        gallery.show()
        return ComponentDriver(gallery)

    yield make
    for gallery in opened:
        gallery.close()
        gallery.deleteLater()


def _rect(flow: ComponentDriver, name: str) -> QRect:
    bounds = flow.observe(object_name=name).bounds
    assert bounds is not None, name
    return QRect(*bounds)


def _picture(flow: ComponentDriver, colour: str) -> QRect:
    """Return the screen rectangle of the one preview painted in colour."""
    x, y, width, height = flow.colour_bounds(colour, object_name=GALLERY)
    return QRect(*(round(value) for value in (x, y, width, height))).translated(
        _rect(flow, GALLERY).topLeft()
    )


@pytest.mark.parametrize("count", [1, 2, 3])
def test_stage_cards_follow_the_width_and_keep_whole_pictures(
    make_gallery, count: int
) -> None:
    stages = STAGES[:count]
    flow = make_gallery(
        **{
            stage: dict(zip(("a", "b"), COLOURS[stage], strict=True))
            for stage in stages
        }
    )
    for width in (1000, 360, 1000):
        flow.resize_window(width, 1000)
        cards = [_rect(flow, f"previewCard_{CARDS[stage]}") for stage in stages]
        run, *others = cards
        if width == 360:
            assert len({(card.left(), card.width()) for card in cards}) == 1
            assert [card.top() for card in cards] == sorted(c.top() for c in cards)
        elif not others:
            assert run.width() > 950
        else:
            assert all(run.right() < card.left() for card in others)
            assert run.top() == others[0].top()
            assert run.bottom() == others[-1].bottom()
        assert not any(a.intersects(b) for a, b in zip(cards, cards[1:], strict=False))

        for stage, card in zip(stages, cards, strict=True):
            left, right = (_picture(flow, colour) for colour in COLOURS[stage])
            assert left.right() < right.left()
            for picture in (left, right):
                assert card.contains(picture)
                assert picture.width() * 3 == pytest.approx(picture.height() * 4, abs=4)


def _long_name_fits(flow: ComponentDriver) -> bool:
    (caption,) = (
        widget
        for widget in flow.visible().widgets
        if widget.text.replace("\n", "") == LONG_NAME
    )
    return "\n" in caption.text and caption.caption_fits and caption.fully_visible


def test_first_pictures_line_up_and_long_names_wrap(make_gallery) -> None:
    run, (first, other) = COLOURS["run"], COLOURS["analysis"]
    flow = make_gallery(
        run={"a": run[0], "b": run[1]},
        analysis={"c": first, "d": other, LONG_NAME: "#208080", "e": "#a06020"},
    )
    assert _picture(flow, run[0]).top() == _picture(flow, first).top()
    flow.resize_window(420, 1400)
    assert _long_name_fits(flow)

    # Now the cards have no spare height, and the later rows need scrolling.
    flow.resize_window(420, 500)
    flow.press_key(Qt.Key.Key_PageDown, object_name="previewGalleryScroll")
    flow.press_key(Qt.Key.Key_PageDown, object_name="previewGalleryScroll")
    assert _long_name_fits(flow)
    flow.click(object_name=f"dataFigureView/analysis/{LONG_NAME}")
    width = _rect(flow, READING).width()
    heading = next(
        widget
        for widget in flow.visible().widgets
        if widget.text.replace("\n", "") == f"Analysis — {LONG_NAME}"
    )
    assert heading.caption_fits and heading.fully_visible
    flow.press_key(Qt.Key.Key_Escape)
    flow.press_key(Qt.Key.Key_PageUp, object_name="previewGalleryScroll")
    flow.press_key(Qt.Key.Key_PageUp, object_name="previewGalleryScroll")
    flow.click(object_name="dataFigureView/run/a")
    assert _rect(flow, READING).width() == width


def test_one_failed_preview_stays_on_its_own_card(make_gallery) -> None:
    flow = make_gallery(
        run={"signal": "#c02020"},
        analysis={"fit": "#2020c0", "residual": "broken"},
    )
    assert _picture(flow, "#c02020").isValid() and _picture(flow, "#2020c0").isValid()
    (error,) = (w for w in flow.visible().widgets if "Preview unavailable" in w.text)
    assert error.text.startswith("residual") and "ValueError" in error.text


class _OnExport(Artist):
    """Call back whenever the figure is drawn at one export resolution."""

    def __init__(self, applies: Callable[[float], bool], call: Callable[[], None]):
        super().__init__()
        self._applies, self._call = applies, call

    def draw(self, renderer) -> None:
        figure = self.get_figure()
        assert figure is not None
        if figure.canvas.is_saving() and self._applies(figure.dpi):
            self._call()


def _fail() -> None:
    raise ValueError("synthetic draw failure")


def _is_reading(dpi: float) -> bool:
    return dpi == DATA_READING_DPI


@pytest.fixture
def area(qapp) -> Iterator[ExperimentFigureArea]:
    widget = ExperimentFigureArea(
        "area",
        AdapterCapabilities(analysis=AnalysisMode.FIT, post_analysis=False),
        schematic=None,
    )
    widget.resize(900, 700)
    widget.show()
    yield widget
    widget.clear_all_figures()
    widget.close()
    widget.deleteLater()


def test_the_reading_fits_the_whole_figure_at_any_size(
    area: ExperimentFigureArea,
) -> None:
    flow = ComponentDriver(area)
    figure = Figure(facecolor="#edf6ff")
    figure.add_axes((0.25, 0.25, 0.5, 0.5)).set_facecolor("#faf5df")
    area.show_figures("run", _collection({"signal": figure}))
    area.select_pane("data")
    with rc_context({"savefig.bbox": "tight", "savefig.pad_inches": 0}):
        flow.click(object_name="dataFigureView/run/signal")
    for size in ((900, 700), (420, 800), (1300, 420)):
        flow.resize_window(*size)
        view = _rect(flow, READING)
        left, top, width, height = flow.colour_bounds("#edf6ff", object_name=READING)
        assert width / height == pytest.approx(4 / 3, abs=0.015)
        assert left == pytest.approx(view.width() - left - width, abs=2)
        assert top == pytest.approx(view.height() - top - height, abs=2)
        assert min(left, top) <= 2
        axes = flow.colour_bounds("#faf5df", object_name=READING)
        assert (axes[0] - left) / width == pytest.approx(0.25, abs=0.01)
        assert axes[2] / width == pytest.approx(0.5, abs=0.01)


def test_previews_are_drawn_once_and_only_while_data_is_open(
    area: ExperimentFigureArea,
) -> None:
    drawn: list[str] = []
    figures = {"a": Figure(), "b": Figure()}
    for name, figure in figures.items():
        figure.add_artist(_OnExport(lambda dpi: True, lambda n=name: drawn.append(n)))
    area.show_figures("run", _collection(figures))
    assert drawn == []
    area.select_pane("data")
    assert drawn == ["a", "b"]


@pytest.mark.parametrize("reopen", [False, True], ids=["leave", "open-another"])
def test_a_reading_abandoned_while_drawing_never_appears(
    area: ExperimentFigureArea, *, reopen: bool
) -> None:
    flow = ComponentDriver(area)
    focused: list[str] = []

    def abandon() -> None:
        if reopen:
            flow.click(object_name="dataFigureView/analysis/fit")
            flow.press_key(Qt.Key.Key_Tab)
            focused.append(flow.focused_input().object_name)
            _fail()
        area.select_pane("guide")
        area.select_pane("data")

    slow = Figure()
    slow.add_artist(_OnExport(_is_reading, abandon))
    area.show_figures("run", _collection({"slow": slow}))
    area.show_figures("analysis", _collection({"fit": Figure(facecolor="#fff2cf")}))
    area.select_pane("data")
    flow.click(object_name="dataFigureView/run/slow")
    texts = {widget.text for widget in flow.visible().widgets}
    if reopen:
        assert "Analysis — fit" in texts
        assert "Unable to render this figure." not in texts
        assert flow.image_center_colour(object_name=READING) == "#fff2cf"
        assert [flow.focused_input().object_name] == focused
    else:
        assert "Back to previews" not in texts
        assert flow.observe(object_name="dataFigureView/run/slow").visible


def _painted(plots: Plots, *panels: tuple[str, str]) -> PaneSummary:
    """Draw one figure per (name, axes colour)."""
    for name, colour in panels:
        draw(plots, name)
        plots[name].axes[0].set_facecolor(colour)
    return PaneSummary()


def _reading(flow: ComponentDriver) -> bool:
    return any(w.text == "Back to previews" for w in flow.visible().widgets)


def _viewable(flow: ComponentDriver) -> list[str]:
    """Return the names whose View figure button is on screen."""
    prefix = "dataFigureView/"
    return [
        widget.object_name.removeprefix(prefix)
        for widget in flow.visible().widgets
        if widget.object_name.startswith(prefix)
    ]


def test_data_follows_a_live_run_and_clears_when_it_fails(qapp, tmp_path) -> None:
    start, add, fail = Event(), Event(), Event()

    def figures(plots: Plots) -> None:
        assert start.wait(20)
        draw(plots, "first")
        assert add.wait(20)
        draw(plots, "second")
        assert fail.wait(20)
        raise ValueError("synthetic acquisition failure")

    with offline_app(qapp, tmp_path, experiment(run_figures=figures)) as (_, flow, _):
        try:
            flow.click("Run")
            flow.select_tab("Data")
            assert flow.observe("No figure yet").visible
            start.set()
            qt_until(lambda: _viewable(flow) == ["run/first"], label="first preview")
            flow.click("View figure")
            assert flow.observe("Run — first").visible
            add.set()
            qt_until(lambda: not _reading(flow), label="reading closed by new figure")
            assert _viewable(flow) == ["run/first", "run/second"]
            flow.click(object_name="dataFigureView/run/second")
            assert _reading(flow)
            fail.set()
            qt_until(lambda: bool(flow.dialogs()), label="failure notice")
        finally:
            for event in (start, add, fail):
                event.set()
        flow.dialog("Run failed").click("OK")
        assert flow.tabs("Data").current == "Data"
        assert not _reading(flow) and _viewable(flow) == []
        assert flow.observe("No figure yet").visible


def test_reading_returns_to_the_same_card_page_and_focus(qapp, tmp_path) -> None:
    fits = [(f"fit {index}", "#ffffff") for index in range(1, 5)]
    fits.append(("fit 5", "#fff2cf"))
    adapter = experiment(
        run_figures=lambda plots: _painted(plots, ("signal", "#eff9ff")),
        analysis=Analysis(
            fn=lambda req, *, plots: _painted(plots, *fits),
            options=None,
            writeback=None,
        ),
        post_analysis=PostAnalysis(
            fn=lambda req, *, plots: _painted(plots, ("signal", "#f4eafa")),
            options=None,
            writeback=None,
        ),
    )
    with offline_app(qapp, tmp_path, adapter) as (_, flow, _):
        press(flow, "Run")
        flow.select_tab("Analysis")
        press(flow, "Analyze")
        flow.select_tab("Post-Analysis")
        press(flow, "Run Post-Analysis")
        flow.select_tab("Data")
        flow.click("Next page")
        control = "dataFigureView/analysis/fit 5"
        placed = flow.observe(object_name=control).bounds

        def came_back() -> bool:
            return (
                not _reading(flow)
                and flow.observe("2 / 2").visible
                and flow.focused_input().object_name == control
                and flow.observe(object_name=control).bounds == placed
            )

        flow.click(object_name=control)
        assert flow.observe("Analysis — fit 5").visible
        assert flow.focused_input().text == "Back to previews"
        assert flow.image_center_colour(object_name=READING) == "#fff2cf"
        flow.click("Back to previews")
        assert came_back()
        flow.press_key(Qt.Key.Key_Space)
        assert flow.observe("Analysis — fit 5").visible
        flow.press_key(Qt.Key.Key_Escape)
        assert came_back()

        flow.press_key(Qt.Key.Key_Space)
        flow.select_tab("Guide")
        flow.select_tab("Data")
        assert not _reading(flow) and flow.observe("2 / 2").visible

        for stage, title, colour in (
            ("run", "Run", "#eff9ff"),
            ("post_analysis", "Post-Analysis", "#f4eafa"),
        ):
            flow.click(object_name=f"dataFigureView/{stage}/signal")
            assert flow.observe(f"{title} — signal").visible
            assert flow.image_center_colour(object_name=READING) == colour
            flow.press_key(Qt.Key.Key_Escape)
            flow.press_key(Qt.Key.Key_PageDown, object_name="previewGalleryScroll")


def test_a_figure_that_only_fails_on_screen_still_saves_and_load_closes_the_reading(
    qapp, tmp_path
) -> None:
    def figures(plots: Plots) -> None:
        draw(plots, "broken", "signal")
        plots["broken"].add_artist(_OnExport(lambda dpi: dpi != SAVE_DPI, _fail))

    with offline_app(qapp, tmp_path, experiment(run_figures=figures)) as (
        app,
        flow,
        first,
    ):
        press(flow, "Run")
        flow.select_tab("Data")
        assert any("Preview unavailable" in w.text for w in flow.visible().widgets)
        flow.click(object_name="dataFigureView/run/broken")
        assert flow.observe("Unable to render this figure.").visible
        flow.click("Save All")
        assert flow.status().text.startswith("Saved ")
        if _reading(flow):
            flow.click("Back to previews")

        other = app.controller.tab_control.new_tab("offline")
        app.window.select_tab_pane(first, "data")
        flow.click(object_name="dataFigureView/run/signal")
        assert _reading(flow)
        app.window.select_tab_pane(other, "run")
        app.window.select_tab_pane(first, "data")
        assert not _reading(flow)

        flow.click(object_name="dataFigureView/run/signal")

        def choose(dialog: RunLoadDialog) -> None:
            chooser = ComponentDriver(dialog)
            (row,) = chooser.table_rows(object_name="load_runs")
            chooser.select_table_row(
                row.columns[0], object_name="load_runs", double_click=True
            )

        modal_action(qapp, lambda: flow.click("Load Data"), [(RunLoadDialog, choose)])
        assert flow.status().text.startswith("Loaded data from ")
        assert not _reading(flow) and _viewable(flow) == []
