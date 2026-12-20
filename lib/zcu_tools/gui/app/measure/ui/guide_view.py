"""Read-only Guide subtab view that renders an adapter's Markdown guide."""

from __future__ import annotations

import html
import math
from pathlib import Path, PurePosixPath
from typing import Any

from markdown_it import MarkdownIt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import MathTextParser
from matplotlib.transforms import Bbox
from mdit_py_plugins.dollarmath import dollarmath_plugin
from PIL import Image
from qtpy.QtCore import QUrl
from qtpy.QtGui import (
    QDesktopServices,
    QFontInfo,
    QImage,
    QPalette,
    QResizeEvent,
    QTextCursor,
    QTextDocument,
    QTextImageFormat,
)
from qtpy.QtWidgets import QTextBrowser, QWidget

from zcu_tools.gui.app.measure.adapter import AdapterGuide

_IMAGE_RESOURCE = QTextDocument.ResourceType.ImageResource.value
# Rendered formulas are served from memory under this URL scheme.
_MATH_SCHEME = "mathtext"
_LOCAL_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg"})
# Qt's HTML importer draws tables without borders; this only styles the HTML
# that markdown-it-py produced.
_STYLESHEET = """
table { border-collapse: collapse; border-width: 1px; border-style: solid;
        border-color: #888888; margin: 6px 0; }
th, td { border-width: 1px; border-style: solid; border-color: #888888;
         padding: 4px 8px; }
pre { background-color: rgba(127, 127, 127, 40); padding: 6px; }
blockquote { margin-left: 16px; }
"""


class GuideView(QTextBrowser):
    """Read-only Markdown view of one adapter's ``AdapterGuide``.

    The view renders ``guide.markdown`` once at construction with markdown-it-py
    (CommonMark plus tables, raw HTML shown as literal text) and shows the
    resulting HTML. Code spans, fenced and indented code blocks, link
    destinations and autolinks keep their text as written. A clicked link goes
    to ``QDesktopServices.openUrl`` unchanged and never navigates this view; a
    bare URL is plain text, not a link.

    TeX between ``$...$`` or ``$$...$$`` inside a line, and a ``$$...$$``
    block on its own lines, renders through matplotlib mathtext as an image
    in the view's font size and text color. The dollarmath library's default
    boundaries allow spaces inside the delimiters and adjacent digits.
    Inline ``$$...$$`` and block math use the same image hook in display mode.
    ``\\$`` is a literal dollar. Expressions mathtext rejects stay as written.

    A relative image path that names a PNG or JPG file directly inside
    ``guide.resource_dir`` is shown, with or without alt text, scaled down to
    the view width when wider and kept at its own size otherwise. Every other
    image stays unloaded and the rest of the guide still renders: a missing
    file, another directory, SVG or any other suffix, a URL with a scheme, or
    any image when ``resource_dir`` is None. Guide content never raises; Qt and
    matplotlib errors other than a mathtext rejection propagate from
    construction.
    """

    def __init__(self, guide: AdapterGuide, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._resource_dir = guide.resource_dir
        self._math_images: dict[str, QImage] = {}
        self.setOpenLinks(False)
        self.anchorClicked.connect(self._open_link)
        document = self._document()
        document.setUndoRedoEnabled(False)
        document.setDefaultStyleSheet(_STYLESHEET)
        parser = MarkdownIt("commonmark", {"html": False}).enable("table")
        parser.use(
            dollarmath_plugin,
            double_inline=True,
            renderer=self._math_html,
        )
        self.setHtml(parser.render(guide.markdown))
        self._fit_images()

    def loadResource(self, type: int, name: QUrl) -> Any:
        """Serve rendered formulas and allowed local images; refuse the rest."""
        if type != _IMAGE_RESOURCE:
            return None
        if name.scheme() == _MATH_SCHEME:
            return self._math_images.get(name.path())
        path = self._local_image_path(name)
        if path is None:
            return None
        image = QImage(str(path))
        return None if image.isNull() else image

    def resizeEvent(self, a0: QResizeEvent | None) -> None:
        super().resizeEvent(a0)
        self._fit_images()

    def _document(self) -> QTextDocument:
        document = self.document()
        if document is None:
            raise RuntimeError("QTextBrowser has no document")
        return document

    def _open_link(self, url: QUrl) -> None:
        QDesktopServices.openUrl(url)

    def _local_image_path(self, name: QUrl) -> Path | None:
        if self._resource_dir is None or name.scheme():
            return None
        relative = PurePosixPath(name.path())
        if relative.parent != PurePosixPath("."):
            return None
        if relative.suffix.lower() not in _LOCAL_IMAGE_SUFFIXES:
            return None
        path = self._resource_dir / relative.name
        return path if path.is_file() else None

    def _math_html(self, content: str, options: dict[str, Any]) -> str:
        """Render one dollarmath token as an image tag, or its source text."""
        display = bool(options["display_mode"])
        image = self._render_math(content)
        if image is None:
            delimiter = "$$" if display else "$"
            return html.escape(f"{delimiter}{content}{delimiter}")
        key = str(len(self._math_images))
        self._math_images[key] = image
        align = "" if display else ' style="vertical-align: middle"'
        return f'<img src="{_MATH_SCHEME}:{key}" alt="math"{align}>'

    def _render_math(self, expression: str) -> QImage | None:
        ratio = self.devicePixelRatioF()
        dpi = self.logicalDpiY() * ratio
        font = FontProperties(size=QFontInfo(self.font()).pointSizeF())
        formula = f"${expression}$"
        try:
            parser = MathTextParser("path")
            metrics = parser.parse(formula, dpi=dpi, prop=font)
            depth_points = parser.parse(formula, dpi=72, prop=font).depth
        except ValueError:
            # Unsupported TeX stays visible as source text.
            return None

        # Negative spacing can move ink outside the net advance. Bound each
        # positioned glyph by its font's design box, including italic overhang.
        boxes = [Bbox.from_bounds(*rect) for rect in metrics.rects]
        pixels_per_point = dpi / 72
        for face, size, *_, x, y in metrics.glyphs:
            pixels_per_unit = size * pixels_per_point / face.units_per_EM
            xmin, ymin, xmax, ymax = face.bbox
            boxes.append(
                Bbox.from_extents(
                    x + xmin * pixels_per_unit,
                    y + ymin * pixels_per_unit,
                    x + xmax * pixels_per_unit,
                    y + ymax * pixels_per_unit,
                )
            )
        if not boxes:
            # A spacing-only expression still has a layout advance.
            boxes.append(
                Bbox.from_bounds(0, -metrics.depth, metrics.width, metrics.height)
            )
        bounds = Bbox.union(boxes)
        # Include a pixel for hinting and a clear outer pixel on each side.
        left = math.floor(bounds.xmin) - 2
        # Keep math_to_image's point-based baseline on the same subpixel.
        baseline_offset = (depth_points * pixels_per_point) % 1
        bottom = math.floor(bounds.ymin + baseline_offset) - 2
        width = math.ceil(bounds.xmax) + 2 - left
        height = math.ceil(bounds.ymax + baseline_offset) + 2 - bottom
        figure = Figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor="none")
        canvas = FigureCanvasAgg(figure)
        # Figure coordinates start at bottom left; the baseline is y=0 in the boxes.
        figure.text(
            -left / width,
            (baseline_offset - bottom) / height,
            formula,
            fontproperties=font,
            color=self.palette().color(QPalette.ColorRole.Text).name(),
        )
        canvas.draw()
        pixels = Image.frombytes(
            "RGBA", canvas.get_width_height(), bytes(canvas.buffer_rgba())
        )
        ink = pixels.getbbox()
        if ink is not None:
            left, top, right, bottom = ink
            pixels = pixels.crop((left - 1, top - 1, right + 1, bottom + 1))
        image = QImage(
            pixels.tobytes(), pixels.width, pixels.height, QImage.Format.Format_RGBA8888
        ).copy()
        image.setDevicePixelRatio(ratio)
        return image

    def _fit_images(self) -> None:
        document = self._document()
        viewport = self.viewport()
        if viewport is None:
            return
        available = viewport.width() - 2 * document.documentMargin()
        if available <= 0:
            return
        placements: list[tuple[int, int, QTextImageFormat]] = []
        block = document.begin()
        while block.isValid():
            fragments = block.begin()
            while not fragments.atEnd():
                fragment = fragments.fragment()
                char_format = fragment.charFormat()
                if char_format.isImageFormat():
                    placements.append(
                        (
                            fragment.position(),
                            fragment.length(),
                            char_format.toImageFormat(),
                        )
                    )
                fragments += 1
            block = block.next()
        cursor = QTextCursor(document)
        for position, length, image_format in placements:
            image = document.resource(_IMAGE_RESOURCE, QUrl(image_format.name()))
            if not isinstance(image, QImage) or image.isNull():
                continue
            natural = image.deviceIndependentSize()
            width = min(natural.width(), available)
            height = natural.height() * width / natural.width()
            if image_format.width() == width and image_format.height() == height:
                continue
            image_format.setWidth(width)
            image_format.setHeight(height)
            cursor.setPosition(position)
            cursor.setPosition(position + length, QTextCursor.MoveMode.KeepAnchor)
            cursor.setCharFormat(image_format)
