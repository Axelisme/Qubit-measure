"""The Guide page: Markdown, formulas, images, and the schematic beside it."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from itertools import pairwise
from pathlib import Path

import pytest
from qtpy.QtCore import QUrl
from qtpy.QtGui import (
    QColor,
    QDesktopServices,
    QImage,
    QTextDocument,
    QTextImageFormat,
)
from qtpy.QtWidgets import QApplication, QTextBrowser, QWidget
from zcu_tools.gui.app.measure.adapter import AdapterGuide, Guide
from zcu_tools.gui.app.measure.ui.guide_view import GuideView
from zcu_tools.gui.app.measure.ui.schematic_view import SchematicView

from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._offline_app import experiment, offline_app

COLOUR = "#2a6fdb"
SCHEMATIC = "guideSchematic"


@pytest.fixture
def show(qapp: QApplication) -> Iterator[Callable[[QWidget], ComponentDriver]]:
    shown: list[QWidget] = []

    def display(widget: QWidget) -> ComponentDriver:
        shown.append(widget)
        widget.resize(500, 400)
        widget.show()
        qapp.processEvents()
        return ComponentDriver(widget)

    yield display
    for widget in shown:
        widget.close()
        widget.deleteLater()


def _guide(markdown: str, directory: Path | None = None) -> GuideView:
    return GuideView(AdapterGuide(markdown=markdown, resource_dir=directory))


def _document(view: GuideView) -> QTextDocument:
    document = view.document()
    assert document is not None
    return document


def _images(view: GuideView) -> dict[str, tuple[QTextImageFormat, QImage | None]]:
    """Map each image in the text to its placement and the loaded picture."""
    images: dict[str, tuple[QTextImageFormat, QImage | None]] = {}
    document = _document(view)
    block = document.begin()
    while block.isValid():
        fragments = block.begin()
        while not fragments.atEnd():
            form = fragments.fragment().charFormat()
            if form.isImageFormat():
                name = form.toImageFormat().name()
                kind = QTextDocument.ResourceType.ImageResource.value
                loaded = document.resource(kind, QUrl(name))
                picture = loaded if isinstance(loaded, QImage) else None
                images[name] = (form.toImageFormat(), picture)
            fragments += 1
        block = block.next()
    return images


def _png(path: Path, width: int, height: int) -> Path:
    image = QImage(width, height, QImage.Format.Format_RGB32)
    image.fill(QColor(COLOUR))
    assert image.save(str(path), "PNG")
    return path


def test_markdown_is_read_only_and_html_stays_text(show) -> None:
    view = _guide(
        "# Overview\n\n<b>raw tag</b>\n\n"
        "| knob | meaning |\n|---|---|\n| gain | amplitude |\n"
    )
    user = show(view)
    text = view.toPlainText()
    assert "Overview" in text and "<b>raw tag</b>" in text
    assert "|---|" not in text
    assert "<table" in _document(view).toHtml()
    view.setFocus()
    user.type_text("x")
    assert view.toPlainText() == text


def test_a_link_opens_in_the_system_browser_as_written(
    show, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[str] = []
    # The real call would start the user's browser.
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url))
    view = _guide("Read [the manual](https://example.org/$x$) first.")
    user = show(view)
    text = view.toPlainText()
    cursor = view.textCursor()
    cursor.setPosition(_document(view).find("manual").selectionStart() + 2)
    viewport = view.viewport()
    assert viewport is not None
    spot = viewport.mapTo(view, view.cursorRect(cursor).center())
    user.click_at(spot.x(), spot.y())
    assert opened == [QUrl("https://example.org/$x$")]
    assert view.toPlainText() == text


def test_formulas_become_pictures_with_room_around_the_ink(show) -> None:
    formulas = (
        r"Energy $E=\hbar\omega$ here.",
        "Spaced $ x $ here.",
        "Next to digits 1$y$2.",
        "Inline $$z$$ here.",
        r"$$\frac{x^2}{y_1}$$",
    )
    view = _guide("\n\n".join(formulas))
    show(view)
    text = view.toPlainText()
    assert "$" not in text and "hbar" not in text and "frac" not in text
    pictures = [picture for _, picture in _images(view).values()]
    assert len(pictures) == len(formulas)
    for picture in pictures:
        assert picture is not None
        ink = _ink(picture)
        assert ink
        right, bottom = picture.width() - 1, picture.height() - 1
        assert all(0 < x < right and 0 < y < bottom for x, y in ink)


def _ink(picture: QImage) -> list[tuple[int, int]]:
    return [
        (x, y)
        for x in range(picture.width())
        for y in range(picture.height())
        if picture.pixelColor(x, y).alpha()
    ]


def test_a_glyph_moved_left_of_the_formula_is_still_drawn(show) -> None:
    view = _guide(r"$R$ and $R\hspace{-4}X\hspace{4}$")
    show(view)
    single, pair = (picture for _, picture in _images(view).values())
    assert single is not None and pair is not None
    columns = sorted({x for x, _ in _ink(pair)})
    assert any(b - a > single.width() for a, b in pairwise(columns))


def test_dollars_outside_formulas_stay_as_written(show) -> None:
    view = _guide(
        "Costs \\$5 or \\$10.\n\nBroken $\\notacommand{x}$ stays.\n\nCode `$z$`.\n\n"
        "> ```text\n> keep $x$ and $$y$$\n> ```\n\n    cost = $x$ + $$y$$\n"
    )
    show(view)
    text = view.toPlainText()
    for kept in (
        "Costs $5 or $10.",
        "Broken $\\notacommand{x}$ stays.",
        "Code $z$.",
        "keep $x$ and $$y$$",
        "cost = $x$ + $$y$$",
    ):
        assert kept in text
    assert _images(view) == {}


def test_only_pictures_beside_the_guide_load_and_wide_ones_shrink(
    show, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "exp"
    folder.mkdir()
    _png(folder / "narrow.png", 40, 20)
    _png(folder / "wide.png", 3000, 300)
    _png(tmp_path / "outside.png", 40, 20)
    (folder / "diagram.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="9" height="9"/>'
    )
    refused = {
        "missing.png",
        "../outside.png",
        "diagram.svg",
        "https://example.org/pulse.png",
    }
    names = ("narrow.png", "wide.png", *sorted(refused))
    markdown = "\n\n".join(f"![]({name})" for name in names) + "\n\nThe end."
    view = _guide(markdown, folder)
    show(view)
    images = _images(view)
    assert {name for name, (_, picture) in images.items() if not picture} == refused
    assert "The end." in view.toPlainText()
    narrow, wide = images["narrow.png"][0], images["wide.png"][0]
    assert (narrow.width(), narrow.height()) == (40, 20)
    viewport = view.viewport()
    assert viewport is not None
    assert 300 < wide.width() <= viewport.width()
    assert wide.height() == pytest.approx(wide.width() / 10, abs=1)

    monkeypatch.chdir(folder)
    unwritten = _guide("![](narrow.png)")
    show(unwritten)
    assert _images(unwritten)["narrow.png"][1] is None


def test_a_schematic_shrinks_to_fit_and_is_never_enlarged(show, tmp_path: Path) -> None:
    user = show(SchematicView(_png(tmp_path / "wide.png", 2400, 1200)))
    for size in ((500, 400), (300, 100)):
        user.resize_window(*size)
        _, _, width, height = user.colour_bounds(COLOUR, object_name=SCHEMATIC)
        assert width == pytest.approx(min(size[0], 2 * size[1]), abs=2)
        assert height == pytest.approx(width / 2, abs=2)
    small = show(SchematicView(_png(tmp_path / "small.png", 120, 60)))
    assert small.colour_bounds(COLOUR, object_name=SCHEMATIC)[2:] == (120, 60)


def test_a_schematic_that_cannot_be_shown_says_why(
    qapp, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    assert SchematicView(None).text() == "(no schematic)"
    missing = tmp_path / "missing.png"
    assert SchematicView(missing).text() == f"Schematic not loaded:\n{missing}"
    assert str(missing) in caplog.text


def test_the_schematic_sits_beside_the_guide_and_leaves_with_it(qapp, tmp_path) -> None:
    source = tmp_path / "guide.md"
    source.write_text("# How to use\n", encoding="utf-8")
    guide = Guide(markdown=source, schematic=_png(tmp_path / "wide.png", 2400, 1200))
    with offline_app(qapp, tmp_path, experiment(guide=guide)) as (app, flow, _):
        flow.select_tab("Guide")
        (page,) = app.window.findChildren(QTextBrowser)
        assert page.toPlainText().strip() == "How to use"
        assert flow.image_center_colour(object_name=SCHEMATIC) == COLOUR
        assert flow.observe(object_name=SCHEMATIC).fully_visible
        flow.select_tab("Run")
        assert not flow.observe(object_name=SCHEMATIC).visible


@pytest.mark.parametrize(
    ("content", "reason"), [(None, "No such file"), (b"\xff\xfe", "not UTF-8")]
)
def test_an_unreadable_guide_still_opens_the_tab_and_says_why(
    qapp,
    tmp_path,
    caplog: pytest.LogCaptureFixture,
    content: bytes | None,
    reason: str,
) -> None:
    source = tmp_path / "unreadable.md"
    if content is not None:
        source.write_bytes(content)
    adapter = experiment(guide=Guide(markdown=source))
    with offline_app(qapp, tmp_path, adapter) as (app, flow, _):
        flow.select_tab("Guide")
        (page,) = app.window.findChildren(QTextBrowser)
        text = page.toPlainText()
        assert str(source) in text and reason in text
    assert any(
        record.levelname == "WARNING" and reason in str(record.exc_info)
        for record in caplog.records
    )
