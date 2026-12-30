"""Renderers and geometry assertions shared by gallery and host contracts."""

from __future__ import annotations

import base64
from io import BytesIO

from matplotlib.figure import Figure
from PIL import Image, ImageDraw
from qtpy.QtCore import QBuffer, QByteArray, QIODevice, QRect, QSize
from qtpy.QtGui import QColor, QPixmap
from qtpy.QtWidgets import QApplication, QLabel, QWidget
from zcu_tools.gui.app.measure.ui.data_figure_preview_gallery import (
    DataFigurePreviewGallery,
)
from zcu_tools.gui.app.measure.ui.figure_pane_layout import FigurePaneLayout
from zcu_tools.gui.app.measure.ui.figure_tile import FigureTileRaster

from tests.gui.app.measure.artifacts._snapshots import ready_figures

# Minimal 1x1 PNG for deterministic fake renderer (opaque, valid for QPixmap)
FAKE_PNG_BYTES = base64.b64decode(
    b"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)


def fake_renderer(_fig: object) -> bytes:
    """Ignore the figure and return a deterministic valid 1x1 PNG."""
    return bytes(FAKE_PNG_BYTES)


def make_png_bytes(width: int, height: int, color: str = "#286ac7") -> bytes:
    """Deterministic PNG bytes of exact size (for aspect-fit regression)."""
    pix = QPixmap(width, height)
    pix.fill(QColor(color))
    ba = QByteArray()
    buf = QBuffer(ba)
    # tolerated: QtPy promotes the binding OpenModeFlag members onto QIODevice at runtime.
    buf.open(QIODevice.WriteOnly)  # pyright: ignore[reportAttributeAccessIssue]
    pix.save(buf, "PNG")
    buf.close()
    # tolerated: SIP supports QByteArray buffer conversion to bytes, which the binding stub omits.
    return bytes(ba)  # pyright: ignore[reportArgumentType]


def renderer_640x480(_fig: object) -> bytes:
    """Ignore the figure and return a fresh 640x480 PNG; requires a Qt application."""
    # Each call returns fresh 640x480 PNG (production screenshot size).
    return make_png_bytes(640, 480, "#286ac7")


def framed_renderer(figure: Figure) -> bytes:
    """Render a 4:3 white raster with a coloured perimeter supplied by its label."""
    image = Image.new("RGB", (640, 480), str(figure.get_label()))
    draw = ImageDraw.Draw(image)
    draw.rectangle((16, 16, 623, 463), fill="white")
    draw.line((32, 448, 320, 32, 608, 448), fill="#333333", width=4)
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _aspect_ratio(size: QSize) -> float:
    if size.height() == 0:
        return 0.0
    return float(size.width()) / float(size.height())


def assert_aspect_fit(
    viewport: QSize, displayed: QSize, original: QSize, *, tol: float = 0.02
) -> None:
    """Assert nonzero maximal viewport fit and original aspect ratio within tol."""
    # Displayed must fit within viewport (allow 1px rounding)
    assert displayed.width() <= viewport.width() + 1, (
        f"width {displayed.width()} > viewport {viewport.width()}"
    )
    assert displayed.height() <= viewport.height() + 1, (
        f"height {displayed.height()} > viewport {viewport.height()}"
    )
    # Must not be cropped to zero
    assert displayed.width() > 0 and displayed.height() > 0
    # Aspect ratio preserved
    orig_ar = _aspect_ratio(original)
    disp_ar = _aspect_ratio(displayed)
    assert abs(orig_ar - disp_ar) < tol, (
        f"aspect {disp_ar:.3f} vs original {orig_ar:.3f}"
    )
    # Displayed should be maximal within viewport: at least one dimension tight (within 2px)
    # For 640x480 -> 396x120 viewport, height should be ~120, width ~160.
    assert (
        abs(displayed.width() - viewport.width()) <= 2
        or abs(displayed.height() - viewport.height()) <= 2
    ), (
        f"not tight {displayed.width()}x{displayed.height()} in {viewport.width()}x{viewport.height()}"
    )


_STAGE_KEYS = {"run": "run", "analysis": "analysis", "post_analysis": "post"}


def stage_card(g: DataFigurePreviewGallery, stage: str) -> QWidget | None:
    """Return the stage's card, or None when this experiment does not have it."""
    return g.findChild(QWidget, f"previewCard_{_STAGE_KEYS[stage]}")


def stage_cards(g: DataFigurePreviewGallery) -> list[str]:
    """Return the stages that have a card, in display order."""
    return [stage for stage in _STAGE_KEYS if stage_card(g, stage) is not None]


def _member_cards(card: QWidget) -> list[QWidget]:
    (members,) = card.findChildren(FigurePaneLayout)
    cards = [members.widget(index) for index in range(1, members.count())]
    return [member for member in cards if member is not None]


def card_state(g: DataFigurePreviewGallery, stage: str) -> str:
    """Return empty, available, or unavailable when any member could not be drawn."""
    card = stage_card(g, stage)
    assert card is not None
    members = _member_cards(card)
    if not members:
        return "empty"
    failed = any(
        label.objectName().startswith("previewError_")
        for member in members
        for label in member.findChildren(QLabel)
    )
    return "unavailable" if failed else "available"


def card_text(g: DataFigurePreviewGallery, stage: str) -> str:
    """Join the text of every label on the stage's card."""
    card = stage_card(g, stage)
    assert card is not None
    return "\n".join(label.text() for label in card.findChildren(QLabel))


def card_image(g: DataFigurePreviewGallery, stage: str) -> FigureTileRaster:
    """Return the stage's single preview image."""
    card = stage_card(g, stage)
    assert card is not None
    (member,) = _member_cards(card)
    (image,) = member.findChildren(FigureTileRaster)
    return image


def show_single_figures(
    g: DataFigurePreviewGallery,
    run: Figure | None = None,
    analysis: Figure | None = None,
    post: Figure | None = None,
) -> None:
    """Show at most one named figure per stage; None leaves that stage empty."""
    figures = {"run": run, "analysis": analysis, "post_analysis": post}
    ready = {stage: ready_figures(figure) for stage, figure in figures.items()}
    g.show_figures({stage: group for stage, group in ready.items() if group})


def no_reading(_stage: str, _member: str) -> bytes:
    """Fail when a gallery without a reading contract is asked for one."""
    raise AssertionError("This gallery does not read figures")


def gallery_geometry_cards(g: DataFigurePreviewGallery) -> dict[str, QRect]:
    """Deliver Qt events and return existing card rectangles in gallery coordinates."""
    # Force layout
    QApplication.processEvents()
    QApplication.processEvents()
    geoms: dict[str, QRect] = {}
    for stage in stage_cards(g):
        card = stage_card(g, stage)
        assert card is not None
        geoms[stage] = card.geometry()
    return geoms
