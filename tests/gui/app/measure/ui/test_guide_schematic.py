"""User-visible Guide schematic on the right side of an experiment tab."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path

import pytest
from qtpy.QtGui import QColor, QImage
from qtpy.QtWidgets import QApplication, QWidget
from zcu_tools.gui.app.measure.adapter import Adapter, Guide
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.session.context_types import (
    CommandOrigin,
    EntryRequest,
    PointCreateRequest,
)

from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._app_launch import launched_measure_app
from tests.gui.app.measure._native_save_support import SavingAdapter

_COLOUR = "#2a6fdb"


def _write_png(path: Path, width: int, height: int) -> Path:
    image = QImage(width, height, QImage.Format.Format_RGB32)
    image.fill(QColor(_COLOUR))
    assert image.save(str(path), "PNG")
    return path


@pytest.fixture
def open_tab(
    qapp: QApplication, tmp_path: Path
) -> Iterator[Callable[[Path | None], QWidget]]:
    """Launch the measure window with one tab whose Guide declares schematic."""
    markdown = tmp_path / "guide.md"
    markdown.write_text("# Schematic fixture\n", encoding="utf-8")
    with ExitStack() as stack:

        def create(schematic: Path | None) -> QWidget:
            registry = Registry()
            registry.register(
                "schematic",
                Adapter(
                    spec=SavingAdapter.spec,
                    make_form=SavingAdapter.make_form,
                    run=SavingAdapter.run,
                    guide=Guide(markdown=markdown, schematic=schematic),
                ),
            )
            app = stack.enter_context(
                launched_measure_app(qapp, tmp_path / "project", registry=registry)
            )
            # Public fixture bootstrap only; the scenario uses visible controls.
            app.controller.entry_control.new_entry(EntryRequest("schematic"))
            app.controller.entry_control.new_point(
                PointCreateRequest("p", "Offline schematic", CommandOrigin("gui"))
            )
            app.controller.tab_control.new_tab("schematic")
            app.window.resize(1280, 800)
            return app.window

        yield create


def test_declared_schematic_fits_right_side_and_keeps_aspect_ratio(
    open_tab: Callable[[Path | None], QWidget], tmp_path: Path
) -> None:
    window = open_tab(_write_png(tmp_path / "wide.png", 2400, 1200))
    flow = ComponentDriver(window)
    shots = tmp_path / "shots"
    flow.click("Close")
    flow.select_tab("Guide")
    assert flow.image_center_colour(object_name="guideSchematic") == _COLOUR
    view = flow.observe(object_name="guideSchematic")
    assert view.fully_visible and view.bounds is not None
    _, _, width, height = flow.colour_bounds(_COLOUR, object_name="guideSchematic")
    assert width <= view.bounds[2] and height <= view.bounds[3]
    assert width == pytest.approx(2 * height, abs=2)
    flow.screenshot(shots / "01-guide-wide.png")

    flow.resize_window(900, 600)
    narrower = flow.observe(object_name="guideSchematic")
    assert narrower.bounds is not None
    _, _, width, height = flow.colour_bounds(_COLOUR, object_name="guideSchematic")
    assert width <= narrower.bounds[2] and height <= narrower.bounds[3]
    assert width == pytest.approx(2 * height, abs=2)
    flow.screenshot(shots / "02-guide-narrow.png")

    flow.select_tab("Run")
    assert not flow.observe(object_name="guideSchematic").visible
    flow.screenshot(shots / "03-run.png")


def test_small_schematic_keeps_its_own_size(
    open_tab: Callable[[Path | None], QWidget], tmp_path: Path
) -> None:
    window = open_tab(_write_png(tmp_path / "small.png", 120, 60))
    flow = ComponentDriver(window)
    flow.click("Close")
    flow.select_tab("Guide")
    _, _, width, height = flow.colour_bounds(_COLOUR, object_name="guideSchematic")
    assert (width, height) == (120, 60)
    flow.screenshot(tmp_path / "shots" / "01-guide-small.png")


def test_undeclared_schematic_shows_notice(
    open_tab: Callable[[Path | None], QWidget], tmp_path: Path
) -> None:
    flow = ComponentDriver(open_tab(None))
    flow.click("Close")
    flow.select_tab("Guide")
    assert flow.observe("(no schematic)").visible
    flow.screenshot(tmp_path / "shots" / "01-guide-none.png")


def test_unreadable_schematic_warns_and_shows_path(
    open_tab: Callable[[Path | None], QWidget],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    missing = tmp_path / "missing.png"
    with caplog.at_level(logging.WARNING):
        flow = ComponentDriver(open_tab(missing))
    assert any(
        record.levelno == logging.WARNING and str(missing) in record.getMessage()
        for record in caplog.records
    )
    flow.click("Close")
    flow.select_tab("Guide")
    view = flow.observe(object_name="guideSchematic")
    assert view.visible
    assert view.text == f"Schematic not loaded:\n{missing}"
    flow.screenshot(tmp_path / "shots" / "01-guide-missing.png")
